from pydantic_settings import BaseSettings
from functools import lru_cache

class Settings(BaseSettings):
    openai_api_key: str
    openai_model: str = "gpt-4o"
    embedding_model: str = "text-embedding-3-small"

    faiss_index_path: str = "data/faiss_index"

    class Config:
        env_file = ".env"

@lru_cache()
def get_settings():
    return Settings()
