from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ENV_FILES = (PROJECT_ROOT / ".env", Path(".env"))
_PLACEHOLDER_PREFIXES = ("your_", "changeme", "<")


def _is_configured_secret(value: str) -> bool:
    stripped = value.strip()
    if not stripped:
        return False
    lowered = stripped.lower()
    return not any(lowered.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_ENV_FILES,
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    database_url: str = "postgresql://tracehub:tracehub@localhost:5432/tracehub"

    # Ingestion security allowlist (comma-separated relative or absolute roots)
    ingest_allowed_roots: str = "corpus,eval/fixtures"

    # Embeddings (Google AI Studio free tier — NO Ollama)
    gemini_api_key: str = ""
    embed_model: str = "gemini-embedding-001"
    embed_dim: int = 768
    embed_batch_size: int = 32
    embedding_cache_only: bool = False

    # Local CPU Cross-Encoder Reranker
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    rerank_abstention_threshold: float = 0.0
    vector_abstention_threshold: float = 0.35
    skip_reranker_load: bool = False

    # Primary free-tier generation (Groq OpenAI-compatible endpoint)
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_api_key: str = ""
    llm_model: str = "openai/gpt-oss-120b"
    llm_timeout_seconds: float = 45.0
    llm_max_tokens: int = 800
    llm_cache_enabled: bool = True

    # Frontend dev CORS origins (comma-separated)
    cors_origins: str = "http://localhost:5173"

    @property
    def cors_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def ingest_allowed_roots_list(self) -> list[str]:
        return [root.strip() for root in self.ingest_allowed_roots.split(",") if root.strip()]

    @property
    def gemini_api_key_configured(self) -> bool:
        return _is_configured_secret(self.gemini_api_key)

    @property
    def llm_api_key_configured(self) -> bool:
        return _is_configured_secret(self.llm_api_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()
