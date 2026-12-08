from __future__ import annotations

import json
import logging
from typing import Any

from aimee.llm.usage import usage_context
from aimee.memory.db import Database
from aimee.memory.embeddings import Embedder

logger = logging.getLogger(__name__)


async def sync_lorebook_vectors(
    db: Database,
    embedder: Embedder | None,
) -> int:
    """Embeds all enabled lorebook entries and refreshes `lorebook_vec`."""
    if embedder is None or not db.vec_enabled:
        return 0
    rows = await db.list_lorebook_entries(enabled_only=True)
    if not rows:
        await db.replace_lorebook_vectors([])
        return 0

    texts: list[str] = []
    ids: list[int] = []
    for row in rows:
        try:
            keys = json.loads(row["trigger_keys"])
            key_str = " ".join(str(k) for k in keys if str(k).strip())
        except (TypeError, json.JSONDecodeError):
            key_str = ""
        combined = f"{row['title']} {key_str} {row['content']}".strip()
        ids.append(int(row["id"]))
        texts.append(combined)

    with usage_context(call_type="embedding_lorebook"):
        vectors = await embedder.embed_texts(texts)
    pairs: list[tuple[int, list[float]]] = []
    for lore_id, vec in zip(ids, vectors, strict=True):
        if vec is not None:
            pairs.append((lore_id, vec))
    written = await db.replace_lorebook_vectors(pairs)
    logger.debug("synced %d/%d lorebook vectors", written, len(rows))
    return written


async def match_lorebook_entries(
    db: Database,
    text: str,
    *,
    recent_context: str = "",
    embedder: Embedder | None = None,
    scope: str = "global",
    character_id: str | None = None,
    limit: int = 5,
    max_chars: int = 1200,
) -> list[dict[str, Any]]:
    """Hybrid keyword + sqlite-vec semantic recall against lorebook_entries.

    Supports global, room, and `character:<account_id>` scopes, SillyTavern `constant`
    entries, recent multi-turn context, and character-budget truncation (3-5 entries).
    """
    scopes = ["global", scope]
    if character_id:
        scopes.append(f"character:{character_id}")
    unique_scopes = list(dict.fromkeys(scopes))

    rows = await db.list_lorebook_entries(enabled_only=True, scopes=unique_scopes)
    if not rows:
        return []

    lowered_text = (text or "").lower()
    lowered_ctx = (recent_context or "").lower()

    entries_by_id: dict[int, dict[str, Any]] = {}
    scores: dict[int, float] = {}
    sources: dict[int, list[str]] = {}

    for row in rows:
        lid = int(row["id"])
        entries_by_id[lid] = row
        score = 0.0
        hit_sources: list[str] = []

        if int(row.get("constant") or 0) == 1:
            score += 10.0
            hit_sources.append("constant")

        try:
            keys = json.loads(row["trigger_keys"])
            if not isinstance(keys, list):
                keys = []
        except (TypeError, json.JSONDecodeError):
            keys = []

        kw_hits_direct = 0
        kw_hits_ctx = 0
        for raw_key in keys:
            k = str(raw_key).strip().lower()
            if not k:
                continue
            if lowered_text and k in lowered_text:
                kw_hits_direct += 1
            elif lowered_ctx and k in lowered_ctx:
                kw_hits_ctx += 1

        title_lower = str(row.get("title") or "").strip().lower()
        if title_lower and len(title_lower) >= 2:
            if lowered_text and title_lower in lowered_text:
                kw_hits_direct += 1
            elif lowered_ctx and title_lower in lowered_ctx:
                kw_hits_ctx += 1

        if kw_hits_direct > 0:
            score += min(3.5, kw_hits_direct * 1.5)
            hit_sources.append("keyword")
        if kw_hits_ctx > 0:
            score += min(2.0, kw_hits_ctx * 0.8)
            if "keyword" not in hit_sources:
                hit_sources.append("context_keyword")

        if score > 0.0:
            scores[lid] = score
            sources[lid] = hit_sources

    # Semantic channel via sqlite-vec `lorebook_vec`
    semantic_query = f"{text}\n{recent_context}".strip()[:600]
    if embedder is not None and db.vec_enabled and semantic_query:
        with usage_context(call_type="embedding_lorebook"):
            q_vec = await embedder.embed_text(semantic_query)
        if q_vec is not None:
            vec_rows = await db.search_lorebook_vec(
                q_vec,
                scopes=unique_scopes,
                limit=max(limit * 3, 12),
            )
            dist_threshold = 0.58 if embedder.is_remote else 0.78
            for vrow in vec_rows:
                lid = int(vrow["id"])
                dist = float(vrow.get("vec_distance", 1.0))
                if dist > dist_threshold:
                    continue
                entries_by_id.setdefault(lid, vrow)
                sim_score = max(0.0, 1.0 - dist) * 2.2
                scores[lid] = scores.get(lid, 0.0) + sim_score
                src_list = sources.setdefault(lid, [])
                if "semantic" not in src_list:
                    src_list.append("semantic")

    if not scores:
        return []

    ranked: list[tuple[float, int, int, dict[str, Any]]] = []
    for lid, base_score in scores.items():
        row = entries_by_id[lid]
        priority = int(row.get("priority") or 10)
        total_score = base_score + (priority / 100.0) * 0.25
        enriched = dict(row)
        enriched["match_score"] = round(total_score, 4)
        enriched["match_sources"] = sources.get(lid, [])
        ranked.append((total_score, priority, -lid, enriched))

    ranked.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)

    selected: list[dict[str, Any]] = []
    used_chars = 0
    for _, _, _, entry in ranked:
        if len(selected) >= limit:
            break
        entry_len = len(str(entry.get("title") or "")) + len(str(entry.get("content") or ""))
        if selected and max_chars > 0 and used_chars + entry_len > max_chars:
            continue
        selected.append(entry)
        used_chars += entry_len

    return selected
