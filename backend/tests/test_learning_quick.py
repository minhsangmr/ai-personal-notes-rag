"""
Phase 5: Quick integration test for the Learning Service (summarize, quiz, flashcards).
"""

import sys
from pathlib import Path

# Ensure the backend directory is in the Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import settings
from app.services.learning_service import LearningService


def test_learning_quick():
    if not settings.NINEROUTER_API_KEY:
        print("NINEROUTER_API_KEY is not set. Skipping the learning test gracefully.")
        return

    print(f"Using Model: {settings.NINEROUTER_MODEL}")
    print(f"Using Provider URL: {settings.NINEROUTER_BASE_URL}")

    learning_service = LearningService()

    # Quick pre-check: ensure there are chunks in the vector store
    rag = learning_service._rag_service
    test_chunks = rag.retrieve("document", top_k=1)
    if not test_chunks:
        print("=" * 60)
        print("WARNING: No chunks found in vector store.")
        print("Please run 'test_pdf_ingest_quick.py' first to ingest test documents.")
        print("=" * 60)
        # We'll still proceed - the service should handle gracefully with empty/fallback responses.

    query = "What is this project about?"

    # ---------------------------------------------------------------
    # 1. Summarize
    # ---------------------------------------------------------------
    print("\n" + "=" * 60)
    print("TEST: summarize")
    print("=" * 60)

    summary_result = learning_service.summarize(query=query, top_k=3)
    print(f"\nScope: {summary_result.scope}")
    print(f"Summary: {summary_result.summary}")
    print(f"Key Points: {summary_result.key_points}")
    print(f"Number of citations: {len(summary_result.citations)}")
    print(f"Number of chunks: {len(summary_result.chunks)}")

    # Non-empty summary if chunks were found; otherwise it's the graceful placeholder
    if summary_result.chunks:
        assert summary_result.summary, "Summary text should be non-empty when chunks exist."
        assert isinstance(summary_result.key_points, list), "key_points should be a list."
    else:
        print("Skipping assertion on summary content because no chunks were retrieved.")

    # ---------------------------------------------------------------
    # 2. Quiz
    # ---------------------------------------------------------------
    print("\n" + "=" * 60)
    print("TEST: generate_quiz")
    print("=" * 60)

    quiz_set = learning_service.generate_quiz(query=query, count=3, top_k=3)
    print(f"\nScope: {quiz_set.scope}")
    print(f"Number of items: {len(quiz_set.items)}")
    for i, item in enumerate(quiz_set.items):
        print(f"\n  Question {i+1}: {item.question}")
        print(f"  Options: {item.options}")
        print(f"  Correct Index: {item.correct_index}")
        print(f"  Explanation: {item.explanation}")
        print(f"  Source Markers: {item.source_markers}")
        print(f"  Difficulty: {item.difficulty}")
        print(f"  Topic: {item.topic}")

    if quiz_set.chunks:
        assert len(quiz_set.items) > 0, "Quiz items should be non-empty when chunks exist."
    else:
        print("Skipping assertion on quiz items because no chunks were retrieved.")

    # ---------------------------------------------------------------
    # 3. Flashcards
    # ---------------------------------------------------------------
    print("\n" + "=" * 60)
    print("TEST: generate_flashcards")
    print("=" * 60)

    flashcard_set = learning_service.generate_flashcards(query=query, count=4, top_k=3)
    print(f"\nScope: {flashcard_set.scope}")
    print(f"Number of cards: {len(flashcard_set.cards)}")
    for i, card in enumerate(flashcard_set.cards):
        print(f"\n  Card {i+1}: {card.front}")
        print(f"  Back: {card.back}")
        print(f"  Hint: {card.hint}")
        print(f"  Topic: {card.topic}")
        print(f"  Source Markers: {card.source_markers}")

    if flashcard_set.chunks:
        assert len(flashcard_set.cards) > 0, "Flashcards should be non-empty when chunks exist."
    else:
        print("Skipping assertion on flashcards because no chunks were retrieved.")

    print("\n" + "=" * 60)
    print("All learning tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    test_learning_quick()