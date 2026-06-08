"""
Quick smoke‑test for VectorStoreService.

Usage::

    cd backend && python tests/test_vector_store_quick.py

Expected output::

    ...
    All vector store checks passed!
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the backend package root is on sys.path when running standalone
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.chunking_service import TextChunk
from app.services.vector_store_service import VectorStoreService


def main() -> None:
    print("Running vector store quick checks...\n")

    # 1. Create service
    svc = VectorStoreService()
    print("  ✓ VectorStoreService created")
    print(f"  ✓ Collection name: {svc._collection_name}")

    # 2. Create 3 sample TextChunk objects
    chunks = [
        TextChunk(
            chunk_id="quick_001",
            document_id="quick_doc",
            chunk_index=0,
            text="Tokenization is the process of splitting text into tokens, "
                 "which are smaller units like words or subwords. It is a "
                 "crucial first step in natural language processing.",
            metadata={"source": "quick_test", "topic": "tokenization"},
        ),
        TextChunk(
            chunk_id="quick_002",
            document_id="quick_doc",
            chunk_index=1,
            text="Embeddings are dense numerical vector representations of "
                 "text that capture semantic meaning. They map words or "
                 "sentences into a high-dimensional space where similar "
                 "meanings are close together.",
            metadata={"source": "quick_test", "topic": "embeddings"},
        ),
        TextChunk(
            chunk_id="quick_003",
            document_id="quick_doc",
            chunk_index=2,
            text="Retrieval-Augmented Generation (RAG) combines a retrieval "
                 "step with a generative model. It first retrieves relevant "
                 "documents from a knowledge base, then uses them as context "
                 "for a large language model to generate answers.",
            metadata={"source": "quick_test", "topic": "rag"},
        ),
    ]
    print(f"  ✓ Created {len(chunks)} TextChunk objects")

    # 3. Reset collection to start clean
    svc.reset_collection()
    print("  ✓ Collection reset")

    # 4. Add chunks
    count = svc.add_chunks(chunks)
    assert count == 3, f"Expected 3 chunks added, got {count}"
    print(f"  ✓ Added {count} chunks to ChromaDB")

    # 5. Check count
    stored_count = svc.count()
    assert stored_count == 3, f"Expected count 3, got {stored_count}"
    print(f"  ✓ Collection count: {stored_count}")

    # 6. Search
    query = "What is the difference between tokenization and embeddings?"
    print(f"\n  Query: \"{query}\"")
    results = svc.similarity_search(query, top_k=5)

    # 7. Assert at least 1 result
    assert len(results) > 0, "Expected at least 1 result from similarity_search"
    print(f"  ✓ Got {len(results)} result(s)\n")

    # 8. Print top results
    print("  Top results:")
    for i, r in enumerate(results, start=1):
        text_preview = r["text"][:80] + "..." if len(r["text"]) > 80 else r["text"]
        print(f"    [{i}] chunk_id  : {r['chunk_id']}")
        print(f"        distance  : {r['distance']:.4f}")
        print(f"        text      : {text_preview}")
        if r["metadata"]:
            print(f"        topic     : {r['metadata'].get('topic', 'N/A')}")
        print()

    # 9. Test idempotency — re-adding same chunks should not blow up
    count2 = svc.add_chunks(chunks)
    print(f"  ✓ Re-adding same chunks: {count2} chunks upserted (idempotent)")

    # 10. Confirm collection still has count >= 3 (upsert doesn't duplicate)
    stored_count2 = svc.count()
    assert stored_count2 == 3, (
        f"Expected count 3 after re-upsert, got {stored_count2}"
    )
    print(f"  ✓ No duplicates after re-upsert; count = {stored_count2}")

    # 11. Edge-case: empty chunks
    try:
        svc.add_chunks([])
        print("  ✗ FAIL: add_chunks([]) should raise ValueError")
        sys.exit(1)
    except ValueError:
        print("  ✓ add_chunks([]) raises ValueError")

    # 12. Edge-case: empty query
    try:
        svc.similarity_search("")
        print("  ✗ FAIL: similarity_search('') should raise ValueError")
        sys.exit(1)
    except ValueError:
        print("  ✓ similarity_search('') raises ValueError")

    print("\nAll vector store checks passed!")


if __name__ == "__main__":
    main()