"""
Phase 1: central configuration for the RAG backend.

All settings live inside a frozen dataclass ``Settings``, accessible
as the module-level ``settings`` singleton.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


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
    LLM_PROVIDER: str = "deepseek"
    DEEPSEEK_API_KEY: str = os.getenv("DEEPSEEK_API_KEY", "")
    DEEPSEEK_API_BASE: str = os.getenv(
        "DEEPSEEK_API_BASE", "https://api.deepseek.com"
    )
    DEEPSEEK_MODEL: str = "deepseek-chat"
    LLM_TEMPERATURE: float = 0.7


settings = Settings()