"""Document upload and processing service.

Handles saving uploaded HTML/PDF files to disk, parsing them,
persisting the cleaned text to ``data/processed/``, and chunking the cleaned
text for downstream use.
"""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path
from typing import Any

import pypdf

from app.services.chunking_service import TextChunk, chunk_text, save_chunks_to_json
from app.services.vector_store_service import VectorStoreService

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


def _safe_filename(filename: str, default_ext: str = ".html") -> str:
    """Return a filesystem-safe version of *filename*.

    Preserves ``.html`` and ``.pdf`` extensions; appends *default_ext*
    otherwise.
    """
    name = filename.replace(" ", "_")
    name = re.sub(r"[^a-zA-Z0-9_.-]", "", name)
    lower_name = name.lower()
    if not any(lower_name.endswith(ext) for ext in (".html", ".pdf")):
        name += default_ext
    return name


def _generate_document_id(filename: str, file_bytes: bytes) -> str:
    """Generate a stable document_id from filename + content hash."""
    hasher = hashlib.md5(usedforsecurity=False)
    hasher.update(filename.encode("utf-8", errors="replace"))
    hasher.update(file_bytes)
    return hasher.hexdigest()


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
    from app.parsers.html_parser import parse_html_file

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


def ingest_pdf(file_bytes: bytes, filename: str) -> dict[str, Any]:
    """Ingest a PDF file: parse, chunk, upsert to vector store.

    Steps
    -----
    1. Generates a stable ``document_id`` from *filename* and *file_bytes*.
    2. Saves the raw PDF under ``data/raw/``.
    3. Reads the PDF page by page via ``pypdf``.
    4. Splits each page into chunks (recursive character splitting).
    5. Re-indexes chunks globally across all pages.
    6. Saves processed text and chunks JSON.
    7. Upserts chunks to the vector store (Qdrant).

    Returns
    -------
    dict
        Keys: ``filename``, ``document_id``, ``pages_processed``,
        ``chunks_indexed``, ``raw_path``, ``processed_path``, ``chunks_path``.
    """
    # 1. Stable document_id
    document_id = _generate_document_id(filename, file_bytes)

    # 2. Save raw file to data/raw/
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    safe_name = _safe_filename(filename, default_ext=".pdf")
    raw_filename = f"{document_id}_{safe_name}"
    raw_path = (DATA_RAW / raw_filename).resolve()
    raw_path.write_bytes(file_bytes)

    # 3. Read PDF page by page
    reader = pypdf.PdfReader(io.BytesIO(file_bytes))
    pages_processed = len(reader.pages)

    all_chunks: list[TextChunk] = []
    full_text_parts: list[str] = []

    for page_idx, page in enumerate(reader.pages):
        page_num = page_idx + 1
        page_text = page.extract_text() or ""
        full_text_parts.append(page_text)

        if not page_text.strip():
            continue

        page_metadata: dict[str, Any] = {
            "filename": filename,
            "source": filename,
            "page": page_num,
        }

        page_chunks = chunk_text(
            document_id=document_id,
            text=page_text,
            metadata=page_metadata,
            strategy="character",
        )
        all_chunks.extend(page_chunks)

    # 4. Re-index chunks globally so chunk_index and chunk_id are unique
    global_chunks: list[TextChunk] = []
    for global_idx, chunk in enumerate(all_chunks):
        chunk_id = f"{document_id}_chunk_{global_idx:04d}"
        meta = dict(chunk.metadata)
        meta["chunk_index"] = global_idx
        meta["chunk_id"] = chunk_id

        global_chunks.append(
            TextChunk(
                chunk_id=chunk_id,
                document_id=document_id,
                chunk_index=global_idx,
                text=chunk.text,
                metadata=meta,
            )
        )

    # 5. Save processed (concatenated) text
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    full_text = "\n\n".join(full_text_parts)
    processed_path = (DATA_PROCESSED / f"{document_id}.txt").resolve()
    processed_path.write_text(full_text, encoding="utf-8")

    # 6. Save chunks JSON
    DATA_CHUNKS.mkdir(parents=True, exist_ok=True)
    chunks_path = (DATA_CHUNKS / f"{document_id}.json").resolve()
    save_chunks_to_json(global_chunks, chunks_path)

    # 7. Upsert to vector store
    vector_store = VectorStoreService()
    chunks_indexed = 0
    if global_chunks:
        chunks_indexed = vector_store.add_chunks(global_chunks)

    return {
        "filename": filename,
        "document_id": document_id,
        "pages_processed": pages_processed,
        "chunks_indexed": chunks_indexed,
        "raw_path": str(raw_path),
        "processed_path": str(processed_path),
        "chunks_path": str(chunks_path),
    }