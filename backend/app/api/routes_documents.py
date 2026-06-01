"""Document upload routes.

Provides ``POST /upload`` which, when mounted under ``/documents`` in the
API router, becomes ``POST /api/documents/upload``.
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, HTTPException, UploadFile

from app.services.document_service import save_upload_file, process_document

router = APIRouter(tags=["documents"])

# Maximum preview length returned in the response
_PREVIEW_LENGTH = 500


@router.post("/upload")
async def upload_document(file: UploadFile):
    """Upload an HTML file, parse it, and return document metadata.

    Accepts only ``.html`` files.  Other extensions are rejected with HTTP 400.
    """

    # --- Validate filename & extension ----------------------------------------
    filename = file.filename or ""
    if not filename:
        raise HTTPException(status_code=400, detail="No filename provided.")

    if not filename.lower().endswith(".html"):
        raise HTTPException(
            status_code=400,
            detail=f"Only .html files are accepted. Got: '{filename}'",
        )

    # --- Read content ---------------------------------------------------------
    try:
        content = await file.read()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to read uploaded file: {exc}")

    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    # --- Generate unique ID & save raw file -----------------------------------
    document_id = uuid.uuid4().hex

    try:
        raw_path = await save_upload_file(content, filename, document_id)
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {exc}")

    # --- Parse & save processed text ------------------------------------------
    try:
        result = process_document(raw_path, document_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Parser error: {exc}")
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Failed to save processed file: {exc}")

    # --- Build response -------------------------------------------------------
    text: str = result["text"]
    return {
        "document_id": result["document_id"],
        "original_filename": filename,
        "title": result["title"],
        "source_url": result["source_url"],
        "saved_date": result["saved_date"],
        "raw_path": result["raw_path"],
        "processed_path": result["processed_path"],
        "chunks_path": result["chunks_path"],
        "chunks_count": result["chunks_count"],
        "text_preview": text[:_PREVIEW_LENGTH],
        "text_length": len(text),
    }
