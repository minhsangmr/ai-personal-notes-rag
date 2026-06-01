"""Text chunking service.

Provides a ``TextChunk`` dataclass and a ``chunk_text`` function that splits
cleaned text into overlapping word-based chunks ready for downstream processing
(e.g. embedding or indexing).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TextChunk:
    """A single chunk of text with its metadata."""

    chunk_id: str
    document_id: str
    chunk_index: int
    text: str
    metadata: dict[str, Any]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def chunk_text(
    document_id: str,
    text: str,
    chunk_size: int = 800,
    overlap: int = 120,
) -> list[TextChunk]:
    """Split *text* into a list of overlapping word-based chunks.

    Parameters
    ----------
    document_id:
        Unique identifier of the source document.
    text:
        Cleaned plain text to chunk.
    chunk_size:
        Maximum number of words per chunk.
    overlap:
        Number of words that consecutive chunks share.

    Returns
    -------
    list[TextChunk]
        Non-empty chunks covering the whole input text.

    Raises
    ------
    ValueError
        If *chunk_size* <= *overlap*.
    ValueError
        If *text* is empty after stripping.
    """
    # --- Validation -----------------------------------------------------------
    if chunk_size <= overlap:
        raise ValueError(
            f"chunk_size ({chunk_size}) must be greater than overlap ({overlap})"
        )

    stripped = text.strip()
    if not stripped:
        raise ValueError("Input text is empty.")

    # --- Normalise whitespace & split into words ------------------------------
    normalised = re.sub(r"\s+", " ", stripped)
    words = normalised.split()

    # --- Sliding window over words --------------------------------------------
    step = chunk_size - overlap
    chunks: list[TextChunk] = []

    for chunk_index, start in enumerate(range(0, len(words), step)):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk_text_str = " ".join(chunk_words)

        # Skip empty (shouldn't happen, but be safe)
        if not chunk_text_str.strip():
            continue

        chunk_id = f"{document_id}_chunk_{chunk_index:04d}"

        metadata: dict[str, Any] = {
            "document_id": document_id,
            "chunk_index": chunk_index,
            "word_count": len(chunk_words),
            "chunk_size": chunk_size,
            "overlap": overlap,
        }

        chunks.append(
            TextChunk(
                chunk_id=chunk_id,
                document_id=document_id,
                chunk_index=chunk_index,
                text=chunk_text_str,
                metadata=metadata,
            )
        )

        # If we've reached the end of the word list, stop
        if end >= len(words):
            break

    return chunks


def save_chunks_to_json(chunks: list[TextChunk], output_path: Path) -> None:
    """Serialize the chunk list to a JSON file.

    Each chunk is written as a dictionary with keys ``chunk_id``,
    ``document_id``, ``chunk_index``, ``text``, and ``metadata``.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = [asdict(chunk) for chunk in chunks]
    output_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )