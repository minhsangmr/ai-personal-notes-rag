"""
Quick test for RAG retrieval and citation formatting.

Verifies:
1. Retrieval is working.
2. At least one chunk is returned.
3. Citations format correctly as S1, S2, etc.
4. If no documents exist in vector store, prints instruction to run test_pdf_ingest_quick.py first.

Usage::
    cd backend && python tests/test_retrieval_quick.py
"""

import sys
from pathlib import Path

# Add project root to python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.vector_store_service import VectorStoreService
from app.services.rag_service import RagService


def main():
    print("Running RAG retrieval quick test...\n")

    # 1. Check if we have chunks in vector store
    vector_store = VectorStoreService()
    try:
        count = vector_store.count()
    except Exception as e:
        print(f"Error connecting to vector store: {e}")
        print("Please ensure Qdrant is running or properly configured.")
        sys.exit(1)

    print(f"Current collection chunk count: {count}")
    if count == 0:
        print("✗ ERROR: Vector store is empty.")
        print("Please run the PDF ingest test first to index sample data:")
        print("    cd backend && python tests/test_pdf_ingest_quick.py")
        sys.exit(1)

    # 2. Run retrieval
    rag_service = RagService(vector_store=vector_store)
    question = "dummy"  # Using "dummy" since the default PDF contains "Dummy PDF file"
    print(f"Retrieving context for question: '{question}'...")
    
    try:
        chunks = rag_service.retrieve(question=question, top_k=3)
    except Exception as e:
        print(f"✗ FAIL: Exception during retrieve: {e}")
        sys.exit(1)

    print(f"Retrieved {len(chunks)} chunks.")
    if not chunks:
        print("✗ FAIL: Expected at least one chunk to be returned.")
        sys.exit(1)

    # 3. Format citations
    try:
        citations = rag_service.format_citations(chunks)
    except Exception as e:
        print(f"✗ FAIL: Exception during format_citations: {e}")
        sys.exit(1)

    print(f"Formatted {len(citations)} citations.")
    
    # Assertions
    assert len(chunks) == len(citations), "Number of chunks and citations should match."
    for idx, citation in enumerate(citations):
        expected_source = f"S{idx+1}"
        assert citation.source == expected_source, f"Expected source {expected_source}, got {citation.source}"
        print(f"  [{citation.source}] (chunk: {citation.chunk_id}): {citation.text_snippet}")

    print("\nTop Chunk Preview:")
    print("-" * 50)
    print(chunks[0].text)
    print("-" * 50)

    # 4. Debug retrieval structure check
    print("\nVerifying debug_retrieval response structure...")
    debug_data = rag_service.debug_retrieval(question=question, top_k=2)
    assert debug_data["question"] == question
    assert len(debug_data["chunks"]) <= 2
    assert len(debug_data["citations"]) == len(debug_data["chunks"])
    print("✓ debug_retrieval structure check passed.")

    print("\nAll RAG retrieval quick checks passed!")


if __name__ == "__main__":
    main()