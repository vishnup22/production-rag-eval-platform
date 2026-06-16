from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
CHROMA_DIR = DATA_DIR / "chroma"
EVAL_RESULTS_DIR = DATA_DIR / "eval_results"
PROMPTS_DIR = ROOT_DIR / "prompts"
GOLDEN_QA_PATH = DATA_DIR / "golden_qa" / "dataset.json"
THRESHOLDS_PATH = ROOT_DIR / "config" / "thresholds.yaml"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str = ""
    anthropic_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"

    embedding_model: str = "all-MiniLM-L6-v2"
    default_model_provider: str = "openai"
    default_model: str = "gpt-4o-mini"

    chunk_size: int = 512
    chunk_overlap: int = 64
    top_k: int = 5
    hybrid_alpha: float = 0.5

    host: str = "0.0.0.0"
    port: int = 8000


@lru_cache
def get_settings() -> Settings:
    return Settings()


def load_thresholds() -> dict[str, Any]:
    if not THRESHOLDS_PATH.exists():
        return {}
    with open(THRESHOLDS_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def ensure_dirs() -> None:
    for d in [DOCUMENTS_DIR, CHROMA_DIR, EVAL_RESULTS_DIR, PROMPTS_DIR]:
        d.mkdir(parents=True, exist_ok=True)
