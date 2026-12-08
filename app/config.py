from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://agentarena:agentarena@localhost:5432/agentarena"
    cors_origins: str = "http://localhost:5173"
    run_poll_interval_seconds: float = 0.5
    event_poll_interval_seconds: float = 0.25
    agent_timeout_seconds: float = 5.0
    agent_max_attempts: int = 2
    credential_ttl_seconds: int = 900
    # Optional LLM analyst. Off by default so the default path needs no credentials.
    # Providers: "ollama_cloud" (hosted, free account), "ollama" (local), "groq" (free tier), "anthropic" (paid).
    analyst_enabled: bool = False
    analyst_provider: str = "ollama_cloud"
    analyst_model: str | None = None
    analyst_base_url: str | None = None
    analyst_api_key: str | None = None
    analyst_effort: str = "low"
    analyst_timeout_seconds: float = 120.0

    @property
    def cors_origin_list(self) -> list[str]:
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
