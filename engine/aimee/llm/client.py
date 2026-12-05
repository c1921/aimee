from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from aimee.persona.loader import LoadedCharacter

logger = logging.getLogger(__name__)

_SYSTEM_FORMAT_RULES = (
    "【聊天输出规范】\n"
    "1. 你正在使用即时通讯软件（类似微信/Element）和对方自然聊天，请用口语化、简短真实的语气回复。\n"
    "2. 请将一次回复拆成 2 到 4 条短气泡，每条之间严格用 `||` 分隔（例如：刚收工||怎么突然想吃烧烤了？||别去上次那家太咸了）。\n"
    "3. 不要输出角色名前缀（如“Luna:”）、不要使用括号动作描写（如“（笑）”或“*叹气*”）、不要使用 Markdown 标题或列表。\n"
    "4. 保持角色人设一致，自然承接历史对话。"
)


def build_chat_messages(
    *,
    character: LoadedCharacter,
    state: dict[str, Any] | None,
    recent_messages: list[dict[str, Any]],
    lore_hits: list[dict[str, Any]] | None = None,
    ooc_directive: str = "",
) -> list[dict[str, str]]:
    """Builds OpenAI-compatible chat messages from character card, dynamic state, lore, and L1 history."""
    persona_parts: list[str] = [
        f"你是 {character.display_name}。",
    ]
    if character.description:
        persona_parts.append(f"【角色简介】\n{character.description}")
    if character.personality:
        persona_parts.append(f"【性格特点】\n{character.personality}")
    if character.scenario:
        persona_parts.append(f"【当前背景】\n{character.scenario}")
    if character.system_prompt:
        persona_parts.append(f"【附加设定】\n{character.system_prompt}")

    if state:
        persona_parts.append(
            f"【此刻状态】心情：{state.get('mood', character.default_mood)}；"
            f"地点：{state.get('location', character.default_location)}；"
            f"正在做：{state.get('activity', character.default_activity)}。"
        )
    else:
        persona_parts.append(
            f"【此刻状态】心情：{character.default_mood}；"
            f"地点：{character.default_location}；正在做：{character.default_activity}。"
        )

    if lore_hits:
        lore_lines = [f"- {item['title']}: {item['content']}" for item in lore_hits]
        persona_parts.append("【世界观/背景记忆】\n" + "\n".join(lore_lines))

    if ooc_directive:
        persona_parts.append(f"【导演戏外提示（自然融入剧情，不要直接提及此提示）】\n{ooc_directive}")

    if character.mes_example:
        persona_parts.append(f"【对话风格参考】\n{character.mes_example}")

    persona_parts.append(_SYSTEM_FORMAT_RULES)

    messages: list[dict[str, str]] = [
        {"role": "system", "content": "\n\n".join(persona_parts)}
    ]

    for msg in recent_messages:
        sender_type = msg.get("sender_type", "human")
        if sender_type == "ooc":
            continue
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        if msg.get("sender_id") == character.account_id:
            messages.append({"role": "assistant", "content": content})
        else:
            sender_name = msg.get("sender_name") or msg.get("sender_id") or "对方"
            messages.append({"role": "user", "content": f"{sender_name}: {content}"})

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

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=self.timeout_seconds)
        return self._client

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()

    async def generate_reply(
        self,
        *,
        character: LoadedCharacter,
        state: dict[str, Any] | None,
        recent_messages: list[dict[str, Any]],
        lore_hits: list[dict[str, Any]] | None = None,
        ooc_directive: str = "",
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
            ooc_directive=ooc_directive,
        )

        endpoint = (
            self.base_url
            if self.base_url.endswith("/chat/completions")
            else f"{self.base_url}/chat/completions"
        )
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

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
                    "llm chat completion ok model=%s elapsed_ms=%d prompt_tokens=%s completion_tokens=%s",
                    self.model,
                    elapsed_ms,
                    usage.get("prompt_tokens"),
                    usage.get("completion_tokens"),
                )
                return text
            except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
                last_exc = exc
                logger.warning("llm request attempt %d failed: %s", attempt + 1, exc)
                if attempt == 0:
                    continue

        assert last_exc is not None
        raise last_exc
