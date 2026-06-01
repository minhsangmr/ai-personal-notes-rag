"""Manual test script for the text chunking service.

Usage:
    python tests/test_chunking_manual.py <path-to-txt-file> [--document-id <id>] [--chunk-size <n>] [--overlap <n>]

Examples:
    python tests/test_chunking_manual.py ../data/processed/abc123.txt
    python tests/test_chunking_manual.py ../data/processed/abc123.txt --document-id my_doc --chunk-size 500 --overlap 80
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure the backend package root is on sys.path when running standalone
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.chunking_service import chunk_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Test text chunking manually.")
    parser.add_argument("file_path", type=str, help="Path to a .txt file to chunk.")
    parser.add_argument(
        "--document-id",
        type=str,
        default="manual_doc",
        help="Document ID (default: 'manual_doc').",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=800,
        help="Maximum number of words per chunk (default: 800).",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=120,
        help="Number of overlapping words between chunks (default: 120).",
    )
    args = parser.parse_args()

    file_path = Path(args.file_path)
    if not file_path.is_file():
        print(f"ERROR: File not found: {file_path}")
        sys.exit(1)

    text = file_path.read_text(encoding="utf-8")

    try:
        chunks = chunk_text(
            document_id=args.document_id,
            text=text,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
        )
    except ValueError as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    print(f"chunks_count: {len(chunks)}")
    print()

    for chunk in chunks[:2]:
        preview = chunk.text[:300]
        if len(chunk.text) > 300:
            preview += "..."
        print(f"chunk_id: {chunk.chunk_id}")
        print(f"word_count: {chunk.metadata['word_count']}")
        print(f"text: {preview}")
        print()


if __name__ == "__main__":
    main()