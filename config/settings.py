"""Typed application settings loaded from environment / .env."""
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---- MongoDB ----
    mongodb_uri: str = Field(default="", description="MongoDB Atlas connection string")
    mongodb_database: str = Field(default="Banking_rag")

    # ---- LLM: Groq (primary + fallback, free tier) ----
    groq_api_key: str = Field(default="")
    groq_model_primary: str = Field(default="openai/gpt-oss-120b")
    groq_model_fallback: str = Field(default="openai/gpt-oss-20b")

    # ---- LLM: Google Gemini (cross-provider final fallback) ----
    google_api_key: str = Field(default="")
    gemini_model: str = Field(default="gemini-1.5-flash")

    # ---- Embeddings ----
    default_embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2"
    )

    # ---- Retrieval ----
    default_top_k: int = Field(default=5)
    context_token_budget: int = Field(default=3000)

    # ---- Rate limiting ----
    redis_url: str = Field(default="")

    # ---- OCR ----
    tesseract_cmd: str = Field(
        default="",
        description="Absolute path to the Tesseract binary. Leave empty to rely on PATH.",
    )
    ocr_language: str = Field(default="eng")

    # ---- Storage & logs ----
    storage_dir: str = Field(default="./storage/originals")
    log_dir: str = Field(default="./logs")

    # ---- App ----
    log_level: str = Field(default="INFO")

    # ---- LangSmith (optional tracing) ----
    langsmith_tracing: bool = Field(default=False)
    langsmith_endpoint: str = Field(default="https://api.smith.langchain.com")
    langsmith_api_key: str = Field(default="")
    langsmith_project: str = Field(default="banking-rag")


settings = Settings()
