"""Manual test script for the HTML parser.

Usage:
    python tests/test_html_parser_manual.py <path-to-html-file>
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the backend package root is on sys.path when running standalone
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.parsers.html_parser import parse_html_file


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python tests/test_html_parser_manual.py <path-to-html-file>")
        sys.exit(1)

    file_path = sys.argv[1]

    try:
        doc = parse_html_file(file_path)
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        sys.exit(1)
    except ValueError as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    print(f"Title: {doc.title}")
    print(f"Source URL: {doc.source_url}")
    print(f"Saved Date: {doc.saved_date}")
    print(f"{'=' * 60}")
    print(doc.text[:2000])


if __name__ == "__main__":
    main()