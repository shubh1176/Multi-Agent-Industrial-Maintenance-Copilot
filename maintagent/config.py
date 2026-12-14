"""Runtime settings, read from environment / .env."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(_env("MA_DATA_DIR", str(ROOT / "data"))))
    db_path: Path = field(default_factory=lambda: Path(_env("MA_DB_PATH", str(ROOT / "data" / "maintagent.db"))))
    # LLM provider: ollama | openai (any OpenAI-compatible endpoint) | fake (tests, no model)
    llm_provider: str = field(default_factory=lambda: _env("MA_LLM_PROVIDER", "ollama"))
    llm_base_url: str = field(default_factory=lambda: _env("MA_LLM_BASE_URL", "http://localhost:11434"))
    llm_api_key: str = field(default_factory=lambda: _env("MA_LLM_API_KEY", ""))
    llm_model: str = field(default_factory=lambda: _env("MA_LLM_MODEL", "qwen3:4b"))
    embed_model: str = field(default_factory=lambda: _env("MA_EMBED_MODEL", "nomic-embed-text"))
    vision_model: str = field(default_factory=lambda: _env("MA_VISION_MODEL", "qwen2.5vl:3b"))
    llm_timeout_s: float = field(default_factory=lambda: float(_env("MA_LLM_TIMEOUT", "600")))
    # Ingestion: how many low-confidence fault entries the LLM may repair per manual
    llm_refine_budget: int = field(default_factory=lambda: int(_env("MA_LLM_REFINE_BUDGET", "40")))
    api_url: str = field(default_factory=lambda: _env("MA_API_URL", "http://localhost:8000"))

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def set_settings(s: Settings) -> None:
    """Override settings (tests)."""
    global _settings
    _settings = s
