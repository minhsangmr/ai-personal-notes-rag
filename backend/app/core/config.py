"""
Phase 1: central configuration for the RAG backend.

All settings live inside a frozen dataclass ``Settings``, accessible
as the module-level ``settings`` singleton.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

_PROJECT_ROOT_DIR = Path(__file__).resolve().parent.parent.parent
load_dotenv(_PROJECT_ROOT_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    # ── App metadata ──────────────────────────────────────────────
    APP_NAME: str = "ai-personal-notes-rag"
    API_PREFIX: str = "/api"

    # ── Paths (resolved relative to project root) ─────────────────
    # Project root is 2 levels up from ``app/core/config.py``
    _PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent
    DATA_DIR: str = str(_PROJECT_ROOT / "data")
    STORAGE_DIR: str = str(_PROJECT_ROOT / "data" / "vector_db")

    # ── Qdrant ────────────────────────────────────────────────────
    QDRANT_COLLECTION: str = "personal_notes"

    # ── Chunking ──────────────────────────────────────────────────
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50

    # ── Retrieval ─────────────────────────────────────────────────
    TOP_K: int = 5

    # ── Embedding ─────────────────────────────────────────────────
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"

    # ── LLM ───────────────────────────────────────────────────────
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "ninerouter")
    NINEROUTER_API_KEY: str = os.getenv("NINEROUTER_API_KEY", "")
    NINEROUTER_BASE_URL: str = os.getenv(
        "NINEROUTER_BASE_URL", "http://localhost:20128/v1"
    )
    NINEROUTER_MODEL: str = os.getenv("NINEROUTER_MODEL", "my-combo-free")
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))


settings = Settings()
