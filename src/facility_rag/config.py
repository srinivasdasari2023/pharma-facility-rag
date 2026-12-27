"""Settings, read from environment variables that start with FACILITY_RAG_."""

from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Principal(BaseModel):
    """An authenticated caller and the document groups they may read."""

    user: str
    groups: frozenset[str]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FACILITY_RAG_", env_file=".env", extra="ignore")

    database: Path = Path("var/facility_rag.db")
    documents_dir: Path = Path("data/documents")
    records_dir: Path = Path("data/records")
    model_dir: Path = Path("var/models/all-MiniLM-L6-v2")

    top_k: int = 4
    candidate_k: int = 20
    # Calibrated on the "dev" questions only. See docs/EVALUATION.md.
    min_similarity: float = 0.40

    # Any server with an OpenAI-compatible /chat/completions endpoint.
    # When llm_base_url is empty, answers are extracted from the sources instead.
    llm_base_url: str = ""
    llm_model: str = ""
    llm_api_key: SecretStr = SecretStr("")
    llm_timeout_seconds: float = 60.0
    # Added to the system prompt. For example, "/no_think" turns off Qwen3's reasoning.
    llm_prompt_suffix: str = ""

    # Maps the SHA-256 of an API key to a principal, as JSON.
    api_keys: dict[str, Principal] = {}
    # Allows calls without a key, limited to the "general" group. Local use only.
    dev_mode: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
