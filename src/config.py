from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Database
    database_url: str

    # Anthropic (Claude LLM)
    anthropic_api_key: str

    # ── Embedding provider (auto-selected) ───────────────────────────────────
    # If OPENAI_API_KEY is set → uses OpenAI text-embedding-3-small/large.
    # Otherwise → falls back to AWS Bedrock Titan Text Embeddings V2.
    # ─────────────────────────────────────────────────────────────────────────

    # OpenAI
    openai_api_key: str = ""
    # "text-embedding-3-small" (cheaper) or "text-embedding-3-large" (higher quality)
    openai_embedding_model: str = "text-embedding-3-small"

    # AWS Bedrock (Titan Text Embeddings V2) — fallback
    # Leave blank if using IAM role or AWS CLI profile; boto3 picks them up automatically
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    aws_region: str = "us-east-1"
    bedrock_embedding_model: str = "amazon.titan-embed-text-v2:0"

    # Embedding dimensions — applies to both providers.
    # OpenAI text-embedding-3-*: supports 256–1536 (small) or 256–3072 (large).
    # Titan V2: supports 256, 512, 1024.
    # 1024 is a safe default for both — no schema change needed.
    embedding_dims: int = 1024

    # LLM
    llm_model: str = "claude-sonnet-4-6"

    # Chunking
    chunk_window_size: int = 5   # turns per rolling window
    chunk_window_step: int = 2   # slide step (50% overlap)

    # Retrieval
    rrf_k: int = 60
    top_k_vector: int = 20
    top_k_fts: int = 20
    top_k_rrf: int = 8
    top_k_final: int = 5

    # OpenAI batch size (up to 2048 per request)
    openai_batch_size: int = 100
    # Titan concurrency (Bedrock has no batch API)
    embed_max_workers: int = 10

    @property
    def use_openai(self) -> bool:
        """True if a real OpenAI key is configured."""
        return bool(self.openai_api_key and self.openai_api_key not in ("", "..."))


settings = Settings()
