"""
Phase 5: Learning Service.
Generates summaries, quizzes, and flashcards from retrieved chunks.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional
import jinja2

from app.core.config import settings
from app.schemas.learning import SummaryResult, QuizItem, QuizSet, Flashcard, FlashcardSet
from app.schemas.rag import Citation, RetrievedChunk
from app.services.rag_service import RagService
from app.services.llm_service import LLMService

logger = logging.getLogger(__name__)


def clean_json_response(raw_text: str) -> str:
    """Strip markdown code block fences if present in the LLM response."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


class LearningService:
    def __init__(self, rag_service: Optional[RagService] = None, llm_service: Optional[LLMService] = None):
        self._rag_service = rag_service or RagService()
        self._llm_service = llm_service or LLMService()

    def _prepare_context_chunks(self, chunks: List[RetrievedChunk]) -> List[Dict[str, Any]]:
        """Prepare chunks in the dict format expected by the jinja2 templates."""
        context_chunks = []
        for i, chunk in enumerate(chunks):
            marker = str(i + 1)
            filename = chunk.metadata.get("source", chunk.metadata.get("filename", "unknown"))
            page = chunk.metadata.get("page_number", chunk.metadata.get("page", "unknown"))
            context_chunks.append({
                "marker": marker,
                "filename": filename,
                "page": page,
                "text": chunk.text
            })
        return context_chunks

    def summarize(self, query: str, top_k: Optional[int] = None) -> SummaryResult:
        """
        Generate a summary of document chunks matching the query.
        """
        chunks = self._rag_service.retrieve(query, top_k=top_k)
        citations = self._rag_service.format_citations(chunks)

        if not chunks:
            return SummaryResult(
                scope=query,
                target=None,
                summary="No relevant information found to summarize.",
                key_points=[],
                citations=[],
                chunks=[]
            )

        prompt_path = settings._PROJECT_ROOT / "app" / "prompts" / "summary.jinja2"
        with open(prompt_path, "r", encoding="utf-8") as f:
            template_str = f.read()

        context_chunks = self._prepare_context_chunks(chunks)
        template = jinja2.Template(template_str)
        prompt = template.render(query=query, chunks=context_chunks)

        raw_response = self._llm_service.generate(prompt)
        cleaned_response = clean_json_response(raw_response)

        try:
            data = json.loads(cleaned_response)
            summary = data.get("summary", "")
            key_points = data.get("key_points", [])
        except Exception as e:
            logger.error(f"Failed to parse LLM response as JSON: {e}. Raw response: {raw_response}")
            summary = raw_response or "Failed to parse generated summary."
            key_points = []

        return SummaryResult(
            scope=query,
            target=None,
            summary=summary,
            key_points=key_points,
            citations=citations,
            chunks=chunks
        )

    def generate_quiz(self, query: str, count: int = 5, top_k: Optional[int] = None) -> QuizSet:
        """
        Generate multiple-choice questions from document chunks matching the query.
        """
        chunks = self._rag_service.retrieve(query, top_k=top_k)
        citations = self._rag_service.format_citations(chunks)

        if not chunks:
            return QuizSet(
                scope=query,
                target=None,
                items=[],
                citations=[],
                chunks=[]
            )

        prompt_path = settings._PROJECT_ROOT / "app" / "prompts" / "quiz.jinja2"
        with open(prompt_path, "r", encoding="utf-8") as f:
            template_str = f.read()

        context_chunks = self._prepare_context_chunks(chunks)
        template = jinja2.Template(template_str)
        prompt = template.render(query=query, count=count, chunks=context_chunks)

        raw_response = self._llm_service.generate(prompt)
        cleaned_response = clean_json_response(raw_response)

        items = []
        try:
            data = json.loads(cleaned_response)
            raw_items = data.get("items", [])
            for item in raw_items:
                # Ensure options is a list and contains exactly 4 items
                options = item.get("options", [])
                if not isinstance(options, list) or len(options) != 4:
                    # Pad or slice to ensure exactly 4 items
                    if len(options) < 4:
                        options = options + ["N/A"] * (4 - len(options))
                    else:
                        options = options[:4]
                
                # correct_index should be integer between 0 and 3
                try:
                    correct_index = int(item.get("correct_index", 0))
                    if correct_index < 0 or correct_index > 3:
                        correct_index = 0
                except ValueError:
                    correct_index = 0

                quiz_item = QuizItem(
                    question=item.get("question", "No question text generated."),
                    options=options,
                    correct_index=correct_index,
                    explanation=item.get("explanation", "No explanation available."),
                    source_markers=item.get("source_markers", []),
                    difficulty=item.get("difficulty"),
                    topic=item.get("topic")
                )
                items.append(quiz_item)
        except Exception as e:
            logger.error(f"Failed to parse or validate LLM response as QuizSet: {e}. Raw: {raw_response}")

        return QuizSet(
            scope=query,
            target=None,
            items=items,
            citations=citations,
            chunks=chunks
        )

    def generate_flashcards(self, query: str, count: int = 8, top_k: Optional[int] = None) -> FlashcardSet:
        """
        Generate flashcards from document chunks matching the query.
        """
        chunks = self._rag_service.retrieve(query, top_k=top_k)
        citations = self._rag_service.format_citations(chunks)

        if not chunks:
            return FlashcardSet(
                scope=query,
                target=None,
                cards=[],
                citations=[],
                chunks=[]
            )

        prompt_path = settings._PROJECT_ROOT / "app" / "prompts" / "flashcards.jinja2"
        with open(prompt_path, "r", encoding="utf-8") as f:
            template_str = f.read()

        context_chunks = self._prepare_context_chunks(chunks)
        template = jinja2.Template(template_str)
        prompt = template.render(query=query, count=count, chunks=context_chunks)

        raw_response = self._llm_service.generate(prompt)
        cleaned_response = clean_json_response(raw_response)

        cards = []
        try:
            data = json.loads(cleaned_response)
            raw_cards = data.get("cards", [])
            for card in raw_cards:
                flashcard = Flashcard(
                    front=card.get("front", "No content"),
                    back=card.get("back", "No content"),
                    hint=card.get("hint"),
                    topic=card.get("topic"),
                    source_markers=card.get("source_markers", [])
                )
                cards.append(flashcard)
        except Exception as e:
            logger.error(f"Failed to parse or validate LLM response as FlashcardSet: {e}. Raw: {raw_response}")

        return FlashcardSet(
            scope=query,
            target=None,
            cards=cards,
            citations=citations,
            chunks=chunks
        )