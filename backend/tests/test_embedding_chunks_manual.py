"""
Manual test script for embedding document chunks.

Usage::

    python tests/test_embedding_chunks_manual.py <chunks-json-path> [--limit N]

Examples::

    python tests/test_embedding_chunks_manual.py ../data/chunks/doc_001.json
    python tests/test_embedding_chunks_manual.py ../data/chunks/doc_001.json --limit 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure the backend package root is on sys.path when running standalone
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.embedding_service import EmbeddingService


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Embed chunks from a chunks JSON file."
    )
    parser.add_argument(
        "chunks_path",
        type=str,
        help="Path to the chunks JSON file (e.g. ../data/chunks/doc_001.json).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=3,
        help="Embed the first N chunks only (default: 3).",
    )
    args = parser.parse_args()

    chunks_path = Path(args.chunks_path).resolve()
    if not chunks_path.is_file():
        print(f"ERROR: File not found: {chunks_path}")
        sys.exit(1)

    # Load chunks
    try:
        data = json.loads(chunks_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        print(f"ERROR: Invalid JSON in {chunks_path}: {e}")
        sys.exit(1)

    if not isinstance(data, list) or len(data) == 0:
        print("ERROR: Chunks file must contain a non‑empty JSON array.")
        sys.exit(1)

    print(f"Loaded {len(data)} chunk(s) from {chunks_path.name}")

    # Slice to limit
    to_embed = data[: args.limit]
    texts_to_embed = []

    # Map chunk_id from both possible key names
    for chunk in to_embed:
        chunk_id = chunk.get("chunk_id", chunk.get("id", "unknown"))
        chunk_text = chunk.get("text", "")
        if not chunk_text.strip():
            print(f"  ⚠ Skipping chunk '{chunk_id}' — empty text")
            continue
        texts_to_embed.append((chunk_id, chunk_text))

    if not texts_to_embed:
        print("ERROR: No non‑empty chunks to embed.")
        sys.exit(1)

    # Embed
    svc = EmbeddingService()
    print(f"\nEmbedding {len(texts_to_embed)} chunk(s) ...")

    chunk_ids = [t[0] for t in texts_to_embed]
    texts = [t[1] for t in texts_to_embed]

    vectors = svc.embed_texts(texts)

    print()
    for chunk_id, vec in zip(chunk_ids, vectors):
        print(f"  chunk_id: {chunk_id}")
        print(f"  vector_dim: {len(vec)}")
        print(f"  first_5: {vec[:5]}")
        print()

    # Verify all vectors have the same dimension
    dims = [len(v) for v in vectors]
    if all(d == dims[0] for d in dims):
        print(f"All vectors have the same dimension ({dims[0]}).")
    else:
        print(f"ERROR: Vectors have inconsistent dimensions: {dims}")
        sys.exit(1)

    print("Chunk embedding manual test passed!")


if __name__ == "__main__":
    main()