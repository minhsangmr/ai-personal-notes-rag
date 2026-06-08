"""Quick self-contained tests for the chunking service.

Run:
    python tests/test_chunking_quick.py

This script does NOT require pytest.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

# Ensure the backend package root is on sys.path when running standalone
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.chunking_service import chunk_text, save_chunks_to_json


def _make_words(n: int) -> str:
    """Return a string of *n* space-separated words."""
    return " ".join(f"word_{i}" for i in range(n))


def test_basic_chunking() -> None:
    """Verify basic word-based chunking with overlap."""
    text = _make_words(50)
    chunks = chunk_text(
        document_id="test_doc",
        text=text,
        chunk_size=20,
        overlap=5,
        strategy="word",
    )

    assert len(chunks) > 0, "Expected at least one chunk"
    # 50 words, step=15 (20-5) → 3 chunks covering all words:
    #   chunk 0: words  0-19  (20 words)
    #   chunk 1: words 15-34  (20 words, overlaps last 5 of chunk 0)
    #   chunk 2: words 30-49  (20 words, overlaps last 5 of chunk 1)
    assert len(chunks) == 3, f"Expected 3 chunks, got {len(chunks)}"

    # Check overlap: chunk2 should start with the last 5 words of chunk1
    chunk1_words = chunks[0].text.split()
    chunk2_words = chunks[1].text.split()
    overlap_words = chunk2_words[:5]
    expected_overlap = chunk1_words[-5:]
    assert (
        overlap_words == expected_overlap
    ), f"Overlap mismatch: {overlap_words} != {expected_overlap}"

    print("  ✓ basic_chunking")


def test_empty_text_raises_value_error() -> None:
    """Empty text must raise ValueError."""
    try:
        chunk_text("d", "", chunk_size=20, overlap=5, strategy="word")
        assert False, "Expected ValueError for empty text"
    except ValueError:
        pass

    try:
        chunk_text("d", "   ", chunk_size=20, overlap=5, strategy="word")
        assert False, "Expected ValueError for whitespace-only text"
    except ValueError:
        pass

    print("  ✓ empty_text_raises_value_error")


def test_chunk_size_le_overlap_raises_value_error() -> None:
    """chunk_size <= overlap must raise ValueError."""
    cases = [
        (10, 10),   # equal
        (10, 15),   # less
    ]
    for size, overlap in cases:
        try:
            chunk_text("d", "some text here", chunk_size=size, overlap=overlap, strategy="word")
            assert False, f"Expected ValueError for chunk_size={size}, overlap={overlap}"
        except ValueError:
            pass

    print("  ✓ chunk_size_le_overlap_raises_value_error")


def test_save_chunks_to_json_writes_valid_json() -> None:
    """save_chunks_to_json must produce a valid JSON file."""
    chunks = chunk_text(
        document_id="json_test",
        text=_make_words(30),
        chunk_size=15,
        overlap=3,
        strategy="word",
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / "chunks.json"
        save_chunks_to_json(chunks, out_path)

        assert out_path.is_file(), "JSON file was not created"
        raw = out_path.read_text(encoding="utf-8")
        data = json.loads(raw)

        assert isinstance(data, list), "Expected a JSON array"
        assert len(data) == len(chunks), "JSON length mismatch"

        for entry in data:
            assert "chunk_id" in entry
            assert "document_id" in entry
            assert "chunk_index" in entry
            assert "text" in entry
            assert "metadata" in entry

    print("  ✓ save_chunks_to_json_writes_valid_json")


def test_metadata_keys_present() -> None:
    """Each chunk's metadata must contain all required keys."""
    chunks = chunk_text(
        document_id="meta_test",
        text=_make_words(25),
        chunk_size=10,
        overlap=2,
        strategy="word",
    )

    required_keys = {"document_id", "chunk_index", "word_count", "chunk_size", "overlap"}
    for chunk in chunks:
        missing = required_keys - chunk.metadata.keys()
        assert not missing, f"Chunk {chunk.chunk_id} missing metadata keys: {missing}"

    print("  ✓ metadata_keys_present")


def test_character_chunking() -> None:
    """Verify recursive character splitting works and returns proper chunks."""
    text = "Hello world. This is a simple test text to verify character splitting.\n\nParagraph two is here."
    chunks = chunk_text(
        document_id="char_test",
        text=text,
        chunk_size=30,
        overlap=5,
        strategy="character",
    )
    assert len(chunks) > 1, f"Expected multiple character chunks, got {len(chunks)}"
    for chunk in chunks:
        assert len(chunk.text) <= 30, f"Chunk too long: {len(chunk.text)}"
        assert chunk.document_id == "char_test"
        assert "chunk_index" in chunk.metadata
        assert "chunk_size" in chunk.metadata
        assert "overlap" in chunk.metadata
    print("  ✓ character_chunking")


def main() -> None:
    print("Running chunking quick checks...\n")
    test_basic_chunking()
    test_empty_text_raises_value_error()
    test_chunk_size_le_overlap_raises_value_error()
    test_save_chunks_to_json_writes_valid_json()
    test_metadata_keys_present()
    test_character_chunking()
    print("\nAll chunking checks passed!")


if __name__ == "__main__":
    main()