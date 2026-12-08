from __future__ import annotations

from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", str(REPO_ROOT / ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ipc_token: str = Field(default="dev-secret-token-change-me", alias="AIMEE_IPC_TOKEN")
    gateway_ws_url: str = Field(default="ws://127.0.0.1:8765/ws", alias="AIMEE_GATEWAY_WS_URL")

    characters_dir: Path = Field(default=Path("../characters"), alias="AIMEE_CHARACTERS_DIR")
    db_path: Path = Field(default=Path("../data/aimee.db"), alias="AIMEE_DB_PATH")
    media_tmp_dir: Path = Field(default=Path("../data/media_tmp"), alias="AIMEE_MEDIA_TMP_DIR")

    control_room_id: str = Field(default="", alias="AIMEE_CONTROL_ROOM_ID")
    human_user_ids: str = Field(default="@you:yourdomain.com", alias="AIMEE_HUMAN_USER_IDS")
    user_display_names: str = Field(default="", alias="AIMEE_USER_DISPLAY_NAMES")

    homeserver_url: str = Field(default="https://matrix.yourdomain.com", alias="AIMEE_HOMESERVER_URL")
    tuwunel_reg_token: str = Field(default="", alias="AIMEE_TUWUNEL_REG_TOKEN")
    credentials_path: Path = Field(
        default=Path("../data/crypto_stores/accounts.json"),
        alias="AIMEE_CREDENTIALS_PATH",
    )

    llm_base_url: str = Field(default="", alias="AIMEE_LLM_BASE_URL")
    llm_api_key: str = Field(default="", alias="AIMEE_LLM_API_KEY")
    arbiter_model: str = Field(default="", alias="AIMEE_ARBITER_MODEL")
    state_model: str = Field(default="", alias="AIMEE_STATE_MODEL")
    chat_model: str = Field(default="", alias="AIMEE_CHAT_MODEL")
    embedding_model: str = Field(default="", alias="AIMEE_EMBEDDING_MODEL")
    embedding_base_url: str = Field(default="", alias="AIMEE_EMBEDDING_BASE_URL")
    embedding_api_key: str = Field(default="", alias="AIMEE_EMBEDDING_API_KEY")
    embedding_dim: int = Field(default=0, alias="AIMEE_EMBEDDING_DIM")
    tts_endpoint: str = Field(default="", alias="AIMEE_TTS_ENDPOINT")

    l1_history_limit: int = Field(default=60, alias="AIMEE_L1_HISTORY_LIMIT")
    l1_max_turns: int = Field(default=30, alias="AIMEE_L1_MAX_TURNS")

    idle_summary_minutes: int = Field(default=30, alias="AIMEE_IDLE_SUMMARY_MINUTES")
    memory_top_k: int = Field(default=5, alias="AIMEE_MEMORY_TOP_K")
    lorebook_top_k: int = Field(default=5, alias="AIMEE_LOREBOOK_TOP_K")
    lorebook_max_chars: int = Field(default=1200, alias="AIMEE_LOREBOOK_MAX_CHARS")

    lifeloop_tick_seconds: int = Field(default=60, alias="AIMEE_LIFELOOP_TICK_SECONDS")
    wake_gate_min_minutes: int = Field(default=15, alias="AIMEE_WAKE_GATE_MIN_MINUTES")
    wake_gate_max_minutes: int = Field(default=30, alias="AIMEE_WAKE_GATE_MAX_MINUTES")
    daily_proactive_limit: int = Field(default=3, alias="AIMEE_DAILY_PROACTIVE_LIMIT")
    proactive_min_idle_minutes: int = Field(default=60, alias="AIMEE_PROACTIVE_MIN_IDLE_MINUTES")
    schedule_protect_minutes: int = Field(default=30, alias="AIMEE_SCHEDULE_PROTECT_MINUTES")

    group_debounce_ms: int = Field(default=2200, alias="AIMEE_GROUP_DEBOUNCE_MS")
    group_followup_gap_s: float = Field(default=1.5, alias="AIMEE_GROUP_FOLLOWUP_GAP_S")
    max_consecutive_ai_turns: int = Field(default=2, alias="AIMEE_MAX_AI_TURNS")
    arbiter_max_tokens: int = Field(default=800, alias="AIMEE_ARBITER_MAX_TOKENS")
    timezone: str = Field(default="Asia/Shanghai", alias="AIMEE_TIMEZONE")

    log_level: str = Field(default="INFO", alias="AIMEE_LOG_LEVEL")
    usage_retention_days: int = Field(default=0, alias="AIMEE_USAGE_RETENTION_DAYS")

    @model_validator(mode="after")
    def _resolve_relative_paths(self) -> Settings:
        for attr in ("characters_dir", "db_path", "media_tmp_dir", "credentials_path"):
            p: Path = getattr(self, attr)
            if not p.is_absolute():
                setattr(self, attr, (REPO_ROOT / p).resolve())
        return self

    @property
    def human_id_set(self) -> set[str]:
        return {uid.strip() for uid in self.human_user_ids.split(",") if uid.strip()}

    @property
    def effective_arbiter_model(self) -> str:
        return self.arbiter_model.strip() or self.state_model.strip() or self.chat_model.strip()

    @property
    def effective_state_model(self) -> str:
        return self.state_model.strip() or self.arbiter_model.strip() or self.chat_model.strip()

    @property
    def effective_embedding_base_url(self) -> str:
        return self.embedding_base_url.strip() or self.llm_base_url.strip()

    @property
    def effective_embedding_api_key(self) -> str:
        return self.embedding_api_key.strip() or self.llm_api_key.strip()

    @property
    def parsed_user_display_names(self) -> dict[str, str]:
        mapping: dict[str, str] = {}
        for item in self.user_display_names.split(","):
            entry = item.strip()
            if not entry or "=" not in entry:
                continue
            uid, name = entry.split("=", 1)
            uid = uid.strip()
            name = name.strip()
            if uid and name:
                mapping[uid] = name
        return mapping
