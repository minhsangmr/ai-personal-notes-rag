import sys
from pathlib import Path

# Ensure the backend directory is in the Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import settings
from app.services.rag_service import RagService

def test_rag_answer_quick():
    if not settings.NINEROUTER_API_KEY:
        print("NINEROUTER_API_KEY is not set. Skipping the RAG answer test gracefully.")
        return

    print(f"Using Model: {settings.NINEROUTER_MODEL}")
    print(f"Using Provider URL: {settings.NINEROUTER_BASE_URL}")

    rag_service = RagService()
    question = "What is this project about?"
    
    print(f"\nQuestion: {question}")
    
    answer_res = rag_service.answer(question=question)

    print("\n--- Answer ---")
    print(answer_res.answer)
    print("\n--- Citations ---")
    for citation in answer_res.citations:
        print(f"[{citation.source}] {citation.text_snippet}")

    assert answer_res.answer, "Answer should be non-empty"

if __name__ == "__main__":
    test_rag_answer_quick()