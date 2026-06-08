"""
Phase 5: Learning endpoints for Summaries, Quizzes, and Flashcards.
"""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field

from fastapi import APIRouter, Depends

from app.schemas.learning import SummaryResult, QuizSet, FlashcardSet
from app.services.learning_service import LearningService

router = APIRouter()


class SummarizeRequest(BaseModel):
    query: str = Field(..., description="The query or scope for the summary.")
    top_k: Optional[int] = Field(None, description="Optional limit on retrieved chunks.")


class QuizRequest(BaseModel):
    query: str = Field(..., description="The query or scope for the quiz.")
    count: int = Field(5, description="Number of quiz questions to generate.")
    top_k: Optional[int] = Field(None, description="Optional limit on retrieved chunks.")


class FlashcardRequest(BaseModel):
    query: str = Field(..., description="The query or scope for the flashcards.")
    count: int = Field(8, description="Number of flashcards to generate.")
    top_k: Optional[int] = Field(None, description="Optional limit on retrieved chunks.")


def get_learning_service() -> LearningService:
    """FastAPI dependency that returns a LearningService instance."""
    return LearningService()


@router.post("/summarize", response_model=SummaryResult)
def summarize(
    request: SummarizeRequest,
    learning_service: LearningService = Depends(get_learning_service),
) -> SummaryResult:
    """
    Generate a summary based on document chunks relevant to the query.
    """
    return learning_service.summarize(
        query=request.query,
        top_k=request.top_k,
    )


@router.post("/quiz", response_model=QuizSet)
def generate_quiz(
    request: QuizRequest,
    learning_service: LearningService = Depends(get_learning_service),
) -> QuizSet:
    """
    Generate multiple-choice quiz questions based on document chunks relevant to the query.
    """
    return learning_service.generate_quiz(
        query=request.query,
        count=request.count,
        top_k=request.top_k,
    )


@router.post("/flashcards", response_model=FlashcardSet)
def generate_flashcards(
    request: FlashcardRequest,
    learning_service: LearningService = Depends(get_learning_service),
) -> FlashcardSet:
    """
    Generate flashcards based on document chunks relevant to the query.
    """
    return learning_service.generate_flashcards(
        query=request.query,
        count=request.count,
        top_k=request.top_k,
    )