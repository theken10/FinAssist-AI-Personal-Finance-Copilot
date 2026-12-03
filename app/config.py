from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PKG_DIR = Path(__file__).resolve().parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Storage
    database_url: str = "sqlite:///./finassist.db"
    qdrant_url: str | None = None  # e.g. http://qdrant:6333 ; None -> embedded in-memory
    qdrant_path: str | None = None  # embedded on-disk mode
    qdrant_collection: str = "finassist_kb"

    # Retrieval
    embedding_backend: str = "hash"  # hash | sentence-transformers
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    min_retrieval_score: float | None = None  # None -> sensible default per backend
    retrieval_k: int = 4

    # LLM
    llm_backend: str = "mock"  # mock | anthropic
    anthropic_api_key: str | None = None
    llm_model: str = "claude-sonnet-5-5"
    llm_max_tokens: int = 1024
    llm_temperature: float | None = None
    price_in_per_mtok: float = 2.0  # USD per 1M input tokens; Claude Sonnet 5.5 example pricing
    price_out_per_mtok: float = 10.0  # USD per 1M output tokens; Claude Sonnet 5.5 example pricing

    # App
    seed_demo_data: bool = True
    action_ttl_minutes: int = 15
    model_dir: str = "models"
    kb_dir: str = str(PKG_DIR / "data" / "kb")

    @property
    def score_threshold(self) -> float:
        if self.min_retrieval_score is not None:
            return self.min_retrieval_score
        return 0.35 if self.embedding_backend == "sentence-transformers" else 0.24
