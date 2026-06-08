from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field
from app.schemas.rag import Citation, RetrievedChunk


class SummaryResult(BaseModel):
    """Result structure for a generated summary."""

    scope: str = Field(..., description="The query or scope for the summary")
    target: Optional[str] = Field(None, description="Optional target or focus of the summary")
    summary: str = Field(..., description="The generated summary text")
    key_points: List[str] = Field(..., description="Key points extracted from the text")
    citations: List[Citation] = Field(default_factory=list, description="Citations supporting the summary")
    chunks: List[RetrievedChunk] = Field(default_factory=list, description="List of retrieved chunks used")


class QuizItem(BaseModel):
    """A single multiple-choice quiz question."""

    question: str = Field(..., description="The quiz question")
    options: List[str] = Field(..., description="List of exactly 4 options")
    correct_index: int = Field(..., description="0-based index of the correct option (0-3)")
    explanation: str = Field(..., description="Explanation of why the correct option is correct")
    source_markers: List[str] = Field(..., description="Source markers referencing chunks (e.g. S1, S2)")
    difficulty: Optional[str] = Field(None, description="Difficulty level of the question")
    topic: Optional[str] = Field(None, description="Topic of the question")


class QuizSet(BaseModel):
    """Set of multiple-choice questions generated from chunks."""

    scope: str = Field(..., description="The query or scope for the quiz")
    target: Optional[str] = Field(None, description="Optional target or focus of the quiz")
    items: List[QuizItem] = Field(..., description="List of generated quiz questions")
    citations: List[Citation] = Field(default_factory=list, description="Citations supporting the quiz")
    chunks: List[RetrievedChunk] = Field(default_factory=list, description="List of retrieved chunks used")


class Flashcard(BaseModel):
    """A single flashcard with front, back, and details."""

    front: str = Field(..., description="The front side of the card (e.g., question, concept)")
    back: str = Field(..., description="The back side of the card (e.g., answer, explanation)")
    hint: Optional[str] = Field(None, description="Optional hint for the card")
    topic: Optional[str] = Field(None, description="Topic or category of the card")
    source_markers: List[str] = Field(..., description="Source markers referencing chunks (e.g. S1, S2)")


class FlashcardSet(BaseModel):
    """Set of flashcards generated from chunks."""

    scope: str = Field(..., description="The query or scope for the flashcards")
    target: Optional[str] = Field(None, description="Optional target or focus of the flashcards")
    cards: List[Flashcard] = Field(..., description="List of generated flashcards")
    citations: List[Citation] = Field(default_factory=list, description="Citations supporting the flashcards")
    chunks: List[RetrievedChunk] = Field(default_factory=list, description="List of retrieved chunks used")