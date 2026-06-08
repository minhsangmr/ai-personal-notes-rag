"""
Phase 3: Chat/retrieval endpoints.
"""

from __future__ import annotations

from typing import Any, Dict, Optional
from pydantic import BaseModel, Field

from fastapi import APIRouter, Depends

from app.schemas.rag import Citation, RetrievedChunk, RagAnswer
from app.services.rag_service import RagService

router = APIRouter()


class AskRequest(BaseModel):
    question: str = Field(..., description="The question to ask the RAG system.")
    top_k: Optional[int] = Field(None, description="Optional limit on retrieved chunks.")


class DebugRetrievalRequest(BaseModel):
    question: str = Field(..., description="The question/query to retrieve context for.")
    top_k: Optional[int] = Field(None, description="Optional limit on retrieved chunks.")


class DebugRetrievalResponse(BaseModel):
    question: str
    citations: list[Citation]
    chunks: list[RetrievedChunk]


def get_rag_service() -> RagService:
    """FastAPI dependency that returns a RagService instance."""
    return RagService()


@router.post("/debug-retrieval", response_model=DebugRetrievalResponse)
def debug_retrieval(
    request: DebugRetrievalRequest,
    rag_service: RagService = Depends(get_rag_service),
) -> Dict[str, Any]:
    """
    Perform similarity search and return debug retrieval details (question, citations, chunks)
    without calling any LLM.
    """
    return rag_service.debug_retrieval(
        question=request.question,
        top_k=request.top_k,
    )


@router.post("/ask", response_model=RagAnswer)
def ask(
    request: AskRequest,
    rag_service: RagService = Depends(get_rag_service),
) -> RagAnswer:
    """
    Perform RAG using the retrieved context and 9Router LLM generation.
    Returns the answer, citations, and chunks.
    """
    return rag_service.answer(
        question=request.question,
        top_k=request.top_k,
    )
