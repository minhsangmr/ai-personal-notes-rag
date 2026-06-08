"""
Manual test script for loading chunks into ChromaDB via VectorStoreService.

Usage::

    python tests/test_vector_store_chunks_manual.py <chunks-json-path> [options]

Options::

    --limit N       Process the first N chunks only (default: all).
    --query TEXT    Search query string (default: "What is this document about?").

Examples::

    python tests/test_vector_store_chunks_manual.py ../data/chunks/doc_001.json
    python tests/test_vector_store_chunks_manual.py ../data/chunks/doc_001.json --limit 5
    python tests/test_vector_store_chunks_manual.py ../data/chunks/doc_001.json --limit 3 --query "main topics"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure the backend package root is on sys.path when running standalone
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.chunking_service import TextChunk
from app.services.vector_store_service import VectorStoreService


def load_chunks_from_json(path: Path) -> list[TextChunk]:
    """Load chunk dicts from a JSON file and convert to ``TextChunk`` objects."""
    data = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(data, list) or len(data) == 0:
        print("ERROR: Chunks file must contain a non‑empty JSON array.")
        sys.exit(1)

    chunks: list[TextChunk] = []
    for item in data:
        chunk_id = item.get("chunk_id", item.get("id", ""))
        document_id = item.get("document_id", item.get("doc_id", "unknown"))
        chunk_index = item.get("chunk_index", 0)
        text = item.get("text", "")
        metadata = item.get("metadata", {})

        if not text.strip():
            print(f"  ⚠ Skipping chunk '{chunk_id}' — empty text")
            continue

        chunks.append(
            TextChunk(
                chunk_id=chunk_id,
                document_id=document_id,
                chunk_index=chunk_index,
                text=text,
                metadata=metadata,
            )
        )

    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Load chunks into ChromaDB and run a similarity search."
    )
    parser.add_argument(
        "chunks_path",
        type=str,
        help="Path to the chunks JSON file (e.g. ../data/chunks/doc_001.json).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process the first N chunks only (default: all).",
    )
    parser.add_argument(
        "--query",
        type=str,
        default="What is this document about?",
        help="Search query string.",
    )
    args = parser.parse_args()

    # ---------------------------------------------------------------
    # 1. Resolve & validate chunks path
    # ---------------------------------------------------------------
    chunks_path = Path(args.chunks_path).resolve()
    if not chunks_path.is_file():
        print(f"ERROR: File not found: {chunks_path}")
        sys.exit(1)

    print(f"Loading chunks from: {chunks_path}")
    chunks = load_chunks_from_json(chunks_path)
    print(f"Loaded {len(chunks)} chunk(s) total")

    # ---------------------------------------------------------------
    # 2. Apply --limit
    # ---------------------------------------------------------------
    limit = args.limit or len(chunks)
    if limit < len(chunks):
        chunks = chunks[:limit]
        print(f"Using first {len(chunks)} chunk(s) (--limit={limit})")
    else:
        print(f"Processing all {len(chunks)} chunk(s)")

    if not chunks:
        print("ERROR: No valid chunks to process.")
        sys.exit(1)

    # ---------------------------------------------------------------
    # 3. Create service & reset
    # ---------------------------------------------------------------
    svc = VectorStoreService()
    svc.reset_collection()
    print("\nCollection reset.")

    # ---------------------------------------------------------------
    # 4. Add chunks to ChromaDB
    # ---------------------------------------------------------------
    n_added = svc.add_chunks(chunks)
    print(f"Added {n_added} chunk(s) to ChromaDB")

    total = svc.count()
    print(f"Collection size after add: {total}")

    # ---------------------------------------------------------------
    # 5. Run similarity search
    # ---------------------------------------------------------------
    query = args.query
    print(f"\nQuery: \"{query}\"")
    results = svc.similarity_search(query, top_k=5)

    if not results:
        print("No results found.")
    else:
        print(f"\nTop {len(results)} result(s):\n")
        for i, r in enumerate(results, start=1):
            text_preview = (
                r["text"][:120] + "..." if len(r["text"]) > 120 else r["text"]
            )
            print(f"  [{i}] chunk_id  : {r['chunk_id']}")
            print(f"      distance  : {r['distance']:.4f}")
            print(f"      text      : {text_preview}")
            if r["metadata"]:
                meta_preview = {
                    k: v for k, v in r["metadata"].items()
                    if k not in ("chunk_id", "document_id")
                }
                print(f"      metadata  : {meta_preview}")
            print()

    # ---------------------------------------------------------------
    # 6. Clean up — reset collection to leave no traces
    # ---------------------------------------------------------------
    svc.reset_collection()
    print("Collection reset (cleaned up).")

    print("\nVector store manual chunks test passed!")


if __name__ == "__main__":
    main()