from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    dataset_name: str
    dataset_path: str
    db_path: str
    llm_model: str
    llm_host: str
    logger_formatter_datefmt: str
    logger_formatter_fmt: str
    logger_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
    logger_name: str
    transformer_device: str
    transformer_embed_dim: int
    transformer_embed_model: str


@lru_cache
def get_settings() -> Settings:
    return Settings()
