"""
Phase 1: Pydantic schemas for RAG operations.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ChunkMetadata(BaseModel):
    """Metadata for a chunk, typically containing source document info."""

    source: str = Field(..., description="The source document name or path")
    document_id: str = Field(..., description="Unique identifier for the document")
    chunk_index: int = Field(..., description="Index of the chunk in the document")

    model_config = {
        "extra": "allow",
    }


class RetrievedChunk(BaseModel):
    """A chunk retrieved from the vector database with metadata and search score."""

    chunk_id: str = Field(..., description="Unique identifier of the chunk")
    document_id: str = Field(..., description="ID of the document this chunk belongs to")
    text: str = Field(..., description="The chunk text content")
    distance: float = Field(..., description="The cosine/distance score from search")
    metadata: Dict[str, Any] = Field(
        default_factory=dict, description="Metadata dictionary"
    )


class Citation(BaseModel):
    """Citation mapping a statement to retrieved source text."""

    source: str = Field(..., description="The source document identifier")
    chunk_id: str = Field(..., description="ID of the cited chunk")
    text_snippet: str = Field(..., description="A snippet of the matching text")


class RagAnswer(BaseModel):
    """Structure of a full RAG-generated answer."""

    answer: str = Field(..., description="The generated response text")
    citations: List[Citation] = Field(
        default_factory=list, description="Citations supporting the answer"
    )