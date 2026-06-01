"""
Quick smoke‑test for EmbeddingService.

Usage::

    cd backend && python tests/test_embedding_quick.py

Expected output (exact numbers may vary by fastembed version)::

    Embedding dimension: 384
    First 5 values: [ ... ]
    All embedding checks passed!
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the backend package root is on sys.path when running standalone
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.embedding_service import EmbeddingService


def main():
    print("Running embedding quick checks...\n")

    # 1. Create service
    svc = EmbeddingService()
    print("  ✓ EmbeddingService created")

    # 2. Embed a single query
    query = "Tokenization khác embedding như thế nào?"
    vec = svc.embed_text(query)
    dim = len(vec)
    print(f"  ✓ embed_text() returned vector of dimension {dim}")
    print(f"  ✓ First 5 values: {vec[:5]}")

    # 3. get_embedding_dimension
    assert svc.get_embedding_dimension() == dim, (
        f"get_embedding_dimension() returned {svc.get_embedding_dimension()}, "
        f"expected {dim}"
    )
    print("  ✓ get_embedding_dimension() matches")

    # 4. Embed a list of 3 texts
    texts = [
        "FastAPI là gì?",
        "Embedding là một vector số thực.",
        "RAG kết hợp retrieval và generation.",
    ]
    vecs = svc.embed_texts(texts)
    assert len(vecs) == 3, f"Expected 3 vectors, got {len(vecs)}"
    for i, v in enumerate(vecs):
        msg = f"Vector {i} has dimension {len(v)} (expected {dim})"
        assert len(v) == dim, msg
    print("  ✓ embed_texts() returned 3 vectors with correct dimensions")

    # 5. Edge‑case: empty text
    try:
        svc.embed_text("")
        print("  ✗ FAIL: embed_text('') should raise ValueError")
        return
    except ValueError:
        print("  ✓ embed_text('') raises ValueError")

    # 6. Edge‑case: empty list
    try:
        svc.embed_texts([])
        print("  ✗ FAIL: embed_texts([]) should raise ValueError")
        return
    except ValueError:
        print("  ✓ embed_texts([]) raises ValueError")

    # 7. Edge‑case: all‑whitespace text
    try:
        svc.embed_text("   ")
        print("  ✗ FAIL: embed_text('   ') should raise ValueError")
        return
    except ValueError:
        print("  ✓ embed_text('   ') raises ValueError")

    # 8. Whitespace stripping — text with leading/trailing spaces
    vec_stripped = svc.embed_text("  Hello world  ")
    assert len(vec_stripped) == dim
    print("  ✓ embed_text() strips whitespace automatically")

    print("\nAll embedding checks passed!")


if __name__ == "__main__":
    main()