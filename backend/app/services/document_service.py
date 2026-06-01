"""Document upload and processing service.

Handles saving uploaded HTML files to disk, parsing them with the HTML parser,
persisting the cleaned text to ``data/processed/``, and chunking the cleaned
text for downstream use.
"""

from __future__ import annotations

import re
from pathlib import Path

from app.parsers.html_parser import parse_html_file
from app.services.chunking_service import TextChunk, chunk_text, save_chunks_to_json

# ---------------------------------------------------------------------------
# Project-level data directories
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DATA_RAW = _PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = _PROJECT_ROOT / "data" / "processed"
DATA_CHUNKS = _PROJECT_ROOT / "data" / "chunks"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _safe_filename(filename: str) -> str:
    """Return a filesystem-safe version of *filename*.

    - Replaces spaces with underscores
    - Removes any character that is not alphanumeric, underscore, hyphen, or dot
    - Ensures the ``.html`` extension is preserved
    """
    name = filename.replace(" ", "_")
    name = re.sub(r"[^a-zA-Z0-9_.-]", "", name)
    if not name.lower().endswith(".html"):
        name += ".html"
    return name


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def save_upload_file(content: bytes, original_filename: str, document_id: str) -> Path:
    """Save *content* to ``data/raw/{document_id}_{safe_name}.html``.

    Creates the ``data/raw/`` directory if it does not exist.

    Returns the absolute path of the saved file.
    """
    DATA_RAW.mkdir(parents=True, exist_ok=True)

    safe_name = _safe_filename(original_filename or "document.html")
    raw_filename = f"{document_id}_{safe_name}"
    raw_path = (DATA_RAW / raw_filename).resolve()

    raw_path.write_bytes(content)
    return raw_path


def process_document(raw_path: Path, document_id: str) -> dict:
    """Parse the HTML file at *raw_path*, save the extracted text, and chunk it.

    Steps
    -----
    1. Calls ``parse_html_file()`` on the saved raw file.
    2. Writes the cleaned text to ``data/processed/{document_id}.txt``.
    3. Chunks the cleaned text with ``chunk_text()`` and saves chunks to
       ``data/chunks/{document_id}.json``.
    4. Returns a dict with the parsed metadata and chunking information.

    Parameters
    ----------
    raw_path:
        Absolute path to the saved HTML file.
    document_id:
        Unique identifier for the document (used as the processed filename).

    Returns
    -------
    dict
        Keys: ``document_id``, ``title``, ``source_url``, ``saved_date``,
        ``text``, ``raw_path``, ``processed_path``, ``chunks_path``,
        ``chunks_count``.
    """
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    DATA_CHUNKS.mkdir(parents=True, exist_ok=True)

    parsed = parse_html_file(str(raw_path))

    processed_path = (DATA_PROCESSED / f"{document_id}.txt").resolve()
    processed_path.write_text(parsed.text, encoding="utf-8")

    # --- Chunk the cleaned text ------------------------------------------------
    chunks: list[TextChunk] = chunk_text(
        document_id=document_id,
        text=parsed.text,
    )
    chunks_path = (DATA_CHUNKS / f"{document_id}.json").resolve()
    save_chunks_to_json(chunks, chunks_path)

    return {
        "document_id": document_id,
        "title": parsed.title,
        "source_url": parsed.source_url,
        "saved_date": parsed.saved_date,
        "text": parsed.text,
        "raw_path": str(raw_path),
        "processed_path": str(processed_path),
        "chunks_path": str(chunks_path),
        "chunks_count": len(chunks),
    }
