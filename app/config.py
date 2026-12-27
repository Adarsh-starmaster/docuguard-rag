from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"

    chunk_size: int = 600
    chunk_overlap: int = 100
    top_k: int = 5
    min_retrieval_score: float = 0.25
    request_timeout_s: float = 30.0
    max_retries: int = 2
    cache_path: str = "data/embedding_cache.json"


settings = Settings()