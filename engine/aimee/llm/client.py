from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx

from aimee.persona.loader import LoadedCharacter, expand_card_macros

logger = logging.getLogger(__name__)

_WEEKDAY_CN = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")


def format_current_time_cn(timezone_name: str = "Asia/Shanghai", now: datetime | None = None) -> str:
    """Formats current local wall-clock time in concise Chinese for RP time anchoring."""
    tz: Any
    try:
        tz = ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, ValueError):
        tz = timezone(timedelta(hours=8))

    dt = now.astimezone(tz) if now is not None else datetime.now(tz)
    hour = dt.hour
    if hour < 6:
        period = "凌晨"
    elif hour < 9:
        period = "早上"
    elif hour < 12:
        period = "上午"
    elif hour < 14:
        period = "中午"
    elif hour < 18:
        period = "下午"
    elif hour < 20:
        period = "傍晚"
    else:
        period = "晚上"
    return f"{dt.strftime('%Y-%m-%d')} {_WEEKDAY_CN[dt.weekday()]} {dt.strftime('%H:%M')}（{period}）"


def format_timestamp_cn(ts_ms: int | None, timezone_name: str = "Asia/Shanghai") -> str:
    if not ts_ms:
        return ""
    tz: Any
    try:
        tz = ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, ValueError):
        tz = timezone(timedelta(hours=8))
    dt = datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=tz)
    return f"{dt.strftime('%m-%d')} {_WEEKDAY_CN[dt.weekday()]} {dt.strftime('%H:%M')}"

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

def _build_format_rules(*, is_direct: bool, is_followup: bool) -> str:
    if is_direct:
        bubble_rule = (
            "2. 请将一次回复拆成 2 到 4 条短气泡，气泡之间严格用 `||` 分隔"
            "（例如：刚收工||怎么突然想吃烧烤了？||别去上次那家太咸了）；单条气泡内禁止使用换行符。\n"
        )
    elif is_followup:
        bubble_rule = (
            "2. 请用 1 到 2 条简短气泡回复，多条之间严格用 `||` 分隔（单条即可说清时不必硬拆多条）；单条气泡内禁止使用换行符。\n"
        )
    else:
        bubble_rule = (
            "2. 请用 1 到 3 条短气泡回复（简单搭话 1 到 2 条即可，不必每次硬凑三条），"
            "多条之间严格用 `||` 分隔；单条气泡内禁止使用换行符。\n"
        )
    return (
        "【聊天输出规范】\n"
        "1. 你正在使用即时通讯软件（类似微信/Element）和对方自然聊天，请用口语化、简短真实的语气回复。\n"
        f"{bubble_rule}"
        "3. 不要输出角色名前缀（如“Luna:”）、不要使用括号动作描写（如“（笑）”或“*叹气*”）、不要使用 Markdown 标题或列表。\n"
        "4. 保持角色人设一致，自然承接历史对话，绝不要提及系统提示词、好感度/信任度数字或自己是 AI。"
    )


def _describe_affinity(score: int) -> str:
    if score <= 20:
        return "疏远/冷淡"
    if score <= 40:
        return "客气/有距离感"
    if score <= 60:
        return "普通熟人"
    if score <= 80:
        return "亲近/熟络"
    return "非常亲密/特别在意"


def _describe_trust(score: int) -> str:
    if score <= 20:
        return "防备/戒心较重"
    if score <= 40:
        return "有所保留"
    if score <= 60:
        return "基本信任"
    if score <= 80:
        return "比较信赖"
    return "深度信任/毫无防备"


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Robustly extracts a JSON object from raw LLM output (with or without markdown fences)."""
    cleaned = raw_text.strip()
    if not cleaned:
        raise ValueError("empty LLM response")

    candidates = [cleaned]
    fence_match = _CODE_FENCE_RE.search(cleaned)
    if fence_match:
        candidates.append(fence_match.group(1).strip())

    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(cleaned[first_brace : last_brace + 1])

    last_err: Exception | None = None
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError as exc:
            last_err = exc
            continue

    raise ValueError(f"failed to parse JSON object from LLM output: {last_err}")


def _merge_l1_turns(
    *,
    character_account_id: str,
    recent_messages: list[dict[str, Any]],
    max_turns: int,
) -> list[dict[str, str]]:
    """Merges consecutive bubbles from the same role into alternating user/assistant turns."""
    by_event_id: dict[str, tuple[str, str]] = {}
    for msg in recent_messages:
        if msg.get("sender_type", "human") == "ooc":
            continue
        ev_id = str(msg.get("event_id") or "").strip()
        text = str(msg.get("content") or "").strip()
        if ev_id and text:
            sname = str(msg.get("sender_name") or msg.get("sender_id") or "对方").strip()
            snippet = text if len(text) <= 28 else f"{text[:27]}…"
            by_event_id[ev_id] = (sname, snippet)

    merged: list[dict[str, str]] = []
    for msg in recent_messages:
        sender_type = msg.get("sender_type", "human")
        if sender_type == "ooc":
            continue
        content = str(msg.get("content", "")).strip()
        if not content:
            continue

        if msg.get("sender_id") == character_account_id:
            if merged and merged[-1]["role"] == "assistant":
                merged[-1]["content"] = f"{merged[-1]['content']}||{content}"
            else:
                merged.append({"role": "assistant", "content": content})
        else:
            sender_name = str(msg.get("sender_name") or msg.get("sender_id") or "对方").strip()
            reply_to_id = str(msg.get("reply_to_id") or "").strip()
            if reply_to_id and reply_to_id in by_event_id:
                q_sender, q_snippet = by_event_id[reply_to_id]
                line = f"{sender_name}（回复 {q_sender}「{q_snippet}」）: {content}"
            else:
                line = f"{sender_name}: {content}"
            if merged and merged[-1]["role"] == "user":
                merged[-1]["content"] = f"{merged[-1]['content']}\n{line}"
            else:
                merged.append({"role": "user", "content": line})

    if max_turns > 0 and len(merged) > max_turns:
        merged = merged[-max_turns:]
    return merged


def build_chat_messages(
    *,
    character: LoadedCharacter,
    state: dict[str, Any] | None,
    recent_messages: list[dict[str, Any]],
    lore_hits: list[dict[str, Any]] | None = None,
    memories: list[dict[str, Any]] | None = None,
    active_promises: list[dict[str, Any]] | None = None,
    cross_room_snippets: list[dict[str, Any]] | None = None,
    ooc_directive: str = "",
    relationship: dict[str, Any] | None = None,
    active_speaker_name: str = "对方",
    max_turns: int = 30,
    is_direct: bool = True,
    present_members: list[str] | None = None,
    is_followup: bool = False,
    current_time_str: str = "",
    focus_quote: str = "",
    timezone_name: str = "Asia/Shanghai",
) -> list[dict[str, str]]:
    """Builds OpenAI-compatible chat messages from character card, dynamic state, relationship, lore, and L1 history."""
    char_name = character.chat_name
    user_name = active_speaker_name.strip() or "对方"

    def _expand(text: str) -> str:
        return expand_card_macros(text, char_name=char_name, user_name=user_name)

    persona_parts: list[str] = [f"你是 {char_name}。"]
    if character.description:
        persona_parts.append(f"【角色简介】\n{_expand(character.description)}")
    if character.personality:
        persona_parts.append(f"【性格特点】\n{_expand(character.personality)}")
    if character.scenario:
        persona_parts.append(f"【当前背景】\n{_expand(character.scenario)}")
    if character.system_prompt:
        persona_parts.append(f"【附加设定】\n{_expand(character.system_prompt)}")

    mood = str(state.get("mood", character.default_mood)) if state else character.default_mood
    location = (
        str(state.get("location", character.default_location))
        if state
        else character.default_location
    )
    activity = (
        str(state.get("activity", character.default_activity))
        if state
        else character.default_activity
    )
    energy = int(state.get("energy", character.default_energy)) if state else character.default_energy
    if current_time_str.strip():
        persona_parts.append(
            f"【当前时间】{current_time_str.strip()}（对话时请自然贴合此时段，不要把白天说成深夜或反之。）"
        )
    persona_parts.append(
        f"【此刻状态】心情：{mood}；地点：{location}；正在做：{activity}；精力：{energy}/100。"
    )

    if relationship:
        affinity = int(relationship.get("affinity", 50))
        trust = int(relationship.get("trust", 50))
        rel_lines = [
            f"【你与 {user_name} 的当前关系】",
            (
                f"好感度：{affinity}/100（{_describe_affinity(affinity)}）｜"
                f"信任度：{trust}/100（{_describe_trust(trust)}）"
            ),
        ]
        dynamic_tag = str(relationship.get("dynamic_tag") or "").strip()
        if dynamic_tag:
            rel_lines.append(f"关系印象：{dynamic_tag}")
        private_notes = str(relationship.get("private_notes") or "").strip()
        if private_notes:
            rel_lines.append(f"内心备注：{private_notes}")
        rel_lines.append(
            "（以上内心状态与关系数值仅供你自然把握语气、态度和分寸，严禁在对话中直接报出数字或提及系统设定。）"
        )
        persona_parts.append("\n".join(rel_lines))

    if lore_hits:
        lore_lines = [f"- {item['title']}: {_expand(str(item['content']))}" for item in lore_hits]
        persona_parts.append("【世界观/背景记忆】\n" + "\n".join(lore_lines))

    if memories:
        mem_lines: list[str] = []
        for item in memories:
            mtype = str(item.get("mem_type") or "episode")
            scope = str(item.get("scope") or "shared")
            if mtype == "user_fact":
                tag = "对方印象"
            elif mtype == "promise":
                tag = "过往约定"
            elif scope == "dm":
                tag = "私聊回忆"
            else:
                tag = "跨场景回忆"
            content_text = _expand(str(item.get("content") or "").strip())
            if content_text:
                mem_lines.append(f"- [{tag}] {content_text}")
        if mem_lines:
            persona_parts.append(
                "【跨场景相关记忆（你自然记得的过往经历，请自然衔接不要生硬背诵）】\n"
                + "\n".join(mem_lines)
            )

    if active_promises:
        prom_lines: list[str] = []
        for prom in active_promises:
            content_text = _expand(str(prom.get("content") or "").strip())
            if not content_text:
                continue
            due_str = format_timestamp_cn(prom.get("due_at"), timezone_name)
            if due_str:
                prom_lines.append(f"- [{due_str}] {content_text}")
            else:
                prom_lines.append(f"- {content_text}")
        if prom_lines:
            persona_parts.append(
                "【尚未履行的约定（跨群聊/私聊均有效，如对方提起请自然延续）】\n"
                + "\n".join(prom_lines)
            )

    if cross_room_snippets:
        bridge_lines: list[str] = []
        for msg in cross_room_snippets:
            scene_tag = "私聊" if msg.get("is_direct") else "群聊"
            sname = str(msg.get("sender_name") or "对方").strip()
            content_text = str(msg.get("content") or "").strip()
            if content_text:
                bridge_lines.append(f"- [{scene_tag}] {sname}: {content_text}")
        if bridge_lines:
            persona_parts.append(
                "【刚才在另一场景的近期对话（仅作自然记忆衔接参考）】\n"
                + "\n".join(bridge_lines)
            )

    if not is_direct:
        group_lines = ["【群聊场景】"]
        if present_members:
            group_lines.append("当前在场成员：" + "、".join(present_members))
        group_lines.append(
            "这是多人实时群聊，请优先围绕当前最新话题自然接话：保持简短（1 到 3 条短气泡，能一句说完就别硬凑三条），"
            "不要因为刚才几轮没说话就一口气逐条补回旧话题，切忌复读自己或别人刚说过的话术与安排，也不要代替别人表态。"
        )
        if focus_quote.strip():
            group_lines.append(
                f"本次回复会引用消息「{focus_quote.strip()}」，请确保你的第一条气泡直接承接这条被引用的内容，不要答非所问。"
            )
        if is_followup:
            group_lines.append(
                "你现在是在群里另一位伙伴发言后的顺势接力/捧哏，请用 1 到 2 条短气泡自然接梗、调侃或补充，切忌长篇大论。"
            )
        persona_parts.append("\n".join(group_lines))

    if character.mes_example:
        persona_parts.append(f"【对话风格参考】\n{_expand(character.mes_example)}")

    if character.post_history_instructions:
        persona_parts.append(f"【持续人设锚定】\n{_expand(character.post_history_instructions)}")

    if ooc_directive:
        persona_parts.append(
            "【当前正在发生的客观场景事实（最高优先级，必须严格遵守，不可忽视、弱化或当作“可能发生”）】\n"
            f"{_expand(ooc_directive)}\n"
            "请把上述场景变化视为此刻已经真实发生、你亲眼看到或切身感受到的客观现实，"
            "据此自然调整你的判断、计划与语气；严禁在对话中提及“导演”“设定”或“提示”字样。"
        )

    persona_parts.append(_build_format_rules(is_direct=is_direct, is_followup=is_followup))

    messages: list[dict[str, str]] = [
        {"role": "system", "content": "\n\n".join(persona_parts)}
    ]
    messages.extend(
        _merge_l1_turns(
            character_account_id=character.account_id,
            recent_messages=recent_messages,
            max_turns=max_turns,
        )
    )
    return messages


class OpenAICompatibleLLMClient:
    """Async OpenAI-compatible `/chat/completions` client powered by httpx."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 45.0,
        temperature: float = 0.85,
        max_tokens: int = 400,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client: httpx.AsyncClient | None = None

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url and self.api_key and self.model)

    def is_configured_for(self, model_override: str | None = None) -> bool:
        target_model = (model_override or "").strip() or self.model
        return bool(self.base_url and self.api_key and target_model)

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=self.timeout_seconds)
        return self._client

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()

    def _endpoint(self) -> str:
        return (
            self.base_url
            if self.base_url.endswith("/chat/completions")
            else f"{self.base_url}/chat/completions"
        )

    async def _post_completion(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool = False,
    ) -> str:
        endpoint = self._endpoint()
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        client = await self._get_client()
        started = time.monotonic()

        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                resp = await client.post(endpoint, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
                text: str = data["choices"][0]["message"]["content"].strip()
                elapsed_ms = int((time.monotonic() - started) * 1000)
                usage = data.get("usage", {})
                logger.info(
                    "llm chat completion ok model=%s json_mode=%s elapsed_ms=%d prompt_tokens=%s completion_tokens=%s",
                    model,
                    json_mode,
                    elapsed_ms,
                    usage.get("prompt_tokens"),
                    usage.get("completion_tokens"),
                )
                return text
            except httpx.HTTPStatusError as exc:
                # Some OpenAI-compatible gateways reject response_format=json_object with 400.
                if json_mode and exc.response.status_code == 400 and "response_format" in payload:
                    logger.debug(
                        "provider rejected response_format=json_object for model=%s; retrying plain",
                        model,
                    )
                    payload.pop("response_format", None)
                    json_mode = False
                    last_exc = exc
                    continue
                last_exc = exc
                logger.warning("llm request attempt %d failed: %s", attempt + 1, exc)
                if attempt == 0:
                    continue
            except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
                last_exc = exc
                logger.warning("llm request attempt %d failed: %s", attempt + 1, exc)
                if attempt == 0:
                    continue

        assert last_exc is not None
        raise last_exc

    async def generate_reply(
        self,
        *,
        character: LoadedCharacter,
        state: dict[str, Any] | None,
        recent_messages: list[dict[str, Any]],
        lore_hits: list[dict[str, Any]] | None = None,
        memories: list[dict[str, Any]] | None = None,
        active_promises: list[dict[str, Any]] | None = None,
        cross_room_snippets: list[dict[str, Any]] | None = None,
        ooc_directive: str = "",
        relationship: dict[str, Any] | None = None,
        active_speaker_name: str = "对方",
        max_turns: int = 30,
        is_direct: bool = True,
        present_members: list[str] | None = None,
        is_followup: bool = False,
        current_time_str: str = "",
        focus_quote: str = "",
        timezone_name: str = "Asia/Shanghai",
    ) -> str:
        if not self.is_configured:
            raise RuntimeError(
                "LLM is not configured (set AIMEE_LLM_BASE_URL, AIMEE_LLM_API_KEY, AIMEE_CHAT_MODEL in .env)"
            )

        messages = build_chat_messages(
            character=character,
            state=state,
            recent_messages=recent_messages,
            lore_hits=lore_hits,
            memories=memories,
            active_promises=active_promises,
            cross_room_snippets=cross_room_snippets,
            ooc_directive=ooc_directive,
            relationship=relationship,
            active_speaker_name=active_speaker_name,
            max_turns=max_turns,
            is_direct=is_direct,
            present_members=present_members,
            is_followup=is_followup,
            current_time_str=current_time_str,
            focus_quote=focus_quote,
            timezone_name=timezone_name,
        )
        return await self._post_completion(
            messages=messages,
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            json_mode=False,
        )

    async def generate_proactive_message(
        self,
        *,
        character: LoadedCharacter,
        state: dict[str, Any] | None,
        recent_messages: list[dict[str, Any]],
        trigger_kind: str,
        promise_content: str = "",
        promise_due_str: str = "",
        lore_hits: list[dict[str, Any]] | None = None,
        memories: list[dict[str, Any]] | None = None,
        active_promises: list[dict[str, Any]] | None = None,
        relationship: dict[str, Any] | None = None,
        active_speaker_name: str = "对方",
        current_time_str: str = "",
        timezone_name: str = "Asia/Shanghai",
    ) -> str:
        if not self.is_configured:
            raise RuntimeError(
                "LLM is not configured (set AIMEE_LLM_BASE_URL, AIMEE_LLM_API_KEY, AIMEE_CHAT_MODEL in .env)"
            )

        messages = build_chat_messages(
            character=character,
            state=state,
            recent_messages=recent_messages,
            lore_hits=lore_hits,
            memories=memories,
            active_promises=active_promises,
            relationship=relationship,
            active_speaker_name=active_speaker_name,
            max_turns=16,
            is_direct=True,
            current_time_str=current_time_str,
            timezone_name=timezone_name,
        )

        if trigger_kind == "promise_due":
            due_hint = f"（约定时间：{promise_due_str}）" if promise_due_str else ""
            directive = (
                f"【主动私信触发：约定时间已到】\n"
                f"你之前和 {active_speaker_name} 约好：{promise_content}{due_hint}。\n"
                "现在时间到了，请你像真正的朋友一样主动发 1 到 2 条简短自然的口语气泡（用 `||` 分隔）"
                "喊对方/确认出发或进展。不要像闹钟或机器人播报提醒，也不要自我介绍。"
            )
        else:
            location = str(state.get("location", character.default_location)) if state else character.default_location
            activity = str(state.get("activity", character.default_activity)) if state else character.default_activity
            directive = (
                f"【主动私信触发：日常随口冒泡】\n"
                f"你此刻在「{location}」，正在「{activity}」，已经有一阵没和 {active_speaker_name} 说话了。\n"
                "请结合你当下的生活状态或共同回忆，顺口发 1 到 2 条轻松简短的气泡（用 `||` 分隔）跟对方搭句话，"
                "不要长篇大论，不要说“好久不见系统提醒”。"
            )

        messages.append({"role": "user", "content": directive})
        return await self._post_completion(
            messages=messages,
            model=self.model,
            temperature=self.temperature,
            max_tokens=260,
            json_mode=False,
        )

    async def complete_json(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.25,
        max_tokens: int = 800,
    ) -> dict[str, Any]:
        target_model = (model or "").strip() or self.model
        if not self.is_configured_for(target_model):
            raise RuntimeError("LLM is not configured for JSON completion")

        last_err: ValueError | None = None
        for attempt in range(2):
            raw = await self._post_completion(
                messages=messages,
                model=target_model,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=True,
            )
            try:
                return _extract_json_object(raw)
            except ValueError as exc:
                last_err = exc
                preview = raw[:120].replace("\n", " ")
                logger.warning(
                    "llm JSON parse failed on attempt %d for model=%s: %s (raw_preview=%r)",
                    attempt + 1,
                    target_model,
                    exc,
                    preview,
                )
        assert last_err is not None
        raise last_err
