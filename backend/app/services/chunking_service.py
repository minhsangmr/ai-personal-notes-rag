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
from typing import Any, Optional

from app.core.config import settings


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
    chunk_size: Optional[int] = None,
    overlap: Optional[int] = None,
    metadata: Optional[dict[str, Any]] = None,
    strategy: str = "character",
) -> list[TextChunk]:
    """Split *text* into overlapping chunks (word-based or character-based).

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
    if chunk_size is None:
        chunk_size = settings.CHUNK_SIZE
    if overlap is None:
        overlap = settings.CHUNK_OVERLAP

    # --- Validation -----------------------------------------------------------
    if chunk_size <= overlap:
        raise ValueError(
            f"chunk_size ({chunk_size}) must be greater than overlap ({overlap})"
        )

    stripped = text.strip()
    if not stripped:
        raise ValueError("Input text is empty.")

    base_meta = dict(metadata) if metadata else {}
    if "document_id" not in base_meta:
        base_meta["document_id"] = document_id

    chunks: list[TextChunk] = []

    if strategy == "word":
        # --- Normalise whitespace & split into words ------------------------------
        normalised = re.sub(r"\s+", " ", stripped)
        words = normalised.split()

        # --- Sliding window over words --------------------------------------------
        step = chunk_size - overlap

        for chunk_index, start in enumerate(range(0, len(words), step)):
            end = start + chunk_size
            chunk_words = words[start:end]
            chunk_text_str = " ".join(chunk_words)

            if not chunk_text_str.strip():
                continue

            chunk_id = f"{document_id}_chunk_{chunk_index:04d}"

            meta: dict[str, Any] = dict(base_meta)
            meta.update({
                "chunk_index": chunk_index,
                "word_count": len(chunk_words),
                "chunk_size": chunk_size,
                "overlap": overlap,
            })

            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    chunk_index=chunk_index,
                    text=chunk_text_str,
                    metadata=meta,
                )
            )

            if end >= len(words):
                break

    else:
        # Recursive character splitting
        separators = ["\n\n", "\n", ". ", " ", ""]

        def _split(text_to_split: str, sep_idx: int) -> list[str]:
            if len(text_to_split) <= chunk_size:
                return [text_to_split]

            if sep_idx >= len(separators):
                # Fallback hard split
                return [text_to_split[i:i+chunk_size] for i in range(0, len(text_to_split), chunk_size - overlap)]

            sep = separators[sep_idx]
            if sep == "":
                splits = list(text_to_split)
            else:
                splits = text_to_split.split(sep)

            res_chunks = []
            current_chunk = []
            current_len = 0

            for s in splits:
                s_len = len(s) + (len(sep) if current_len > 0 else 0)
                if current_len + s_len > chunk_size and current_chunk:
                    chunk_str = sep.join(current_chunk)
                    if len(chunk_str) > chunk_size:
                        res_chunks.extend(_split(chunk_str, sep_idx + 1))
                    else:
                        res_chunks.append(chunk_str)

                    # Overlap
                    overlap_chunk = []
                    overlap_len = 0
                    for item in reversed(current_chunk):
                        item_len = len(item) + (len(sep) if overlap_len > 0 else 0)
                        if overlap_len + item_len <= overlap:
                            overlap_chunk.insert(0, item)
                            overlap_len += item_len
                        else:
                            break
                    current_chunk = overlap_chunk
                    current_len = overlap_len

                current_chunk.append(s)
                current_len += len(s) + (len(sep) if current_len > 0 else 0)

            if current_chunk:
                chunk_str = sep.join(current_chunk)
                if len(chunk_str) > chunk_size:
                    res_chunks.extend(_split(chunk_str, sep_idx + 1))
                else:
                    res_chunks.append(chunk_str)

            return res_chunks

        raw_chunks = _split(stripped, 0)
        
        for i, c in enumerate(raw_chunks):
            if not c.strip():
                continue
            chunk_id = f"{document_id}_chunk_{i:04d}"
            meta = dict(base_meta)
            meta.update({
                "chunk_index": i,
                "chunk_size": chunk_size,
                "overlap": overlap,
                "word_count": len(c.split()),
            })

            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    chunk_index=i,
                    text=c,
                    metadata=meta,
                )
            )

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