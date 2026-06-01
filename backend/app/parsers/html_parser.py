"""HTML parser for SingleFile-saved web pages and generic HTML files."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup, Comment

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class ParsedDocument:
    """Structured result of parsing an HTML file."""

    title: str
    source_url: str | None
    saved_date: str | None
    text: str
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_REMOVE_TAGS = {"script", "style", "svg", "noscript", "iframe", "canvas"}

_CONTENT_TAGS = {
    "h1", "h2", "h3", "h4",
    "p", "li", "code", "pre", "blockquote", "table",
}

# Patterns that indicate noise rather than content
_NOISE_PATTERNS = re.compile(
    r"(data:image/|data:font/|data:application/|base64,|@font-face|"
    r"\{[\s\S]{0,5}(display|margin|padding|font-size|color|background)"
    r"|\.[\w-]+\s*\{)",
    re.IGNORECASE,
)

_WHITESPACE_RUN = re.compile(r"[ \t]+")
_BLANK_LINES = re.compile(r"\n{3,}")

# ---------------------------------------------------------------------------
# Helper: extract SingleFile metadata from HTML comments
# ---------------------------------------------------------------------------


def _extract_singlefile_metadata(soup: BeautifulSoup) -> tuple[str | None, str | None]:
    """Return (source_url, saved_date) from a SingleFile comment, if present.

    Expected comment format::

        Page saved with SingleFile
        url: https://example.com/article
        saved date: Sun May 31 2026 16:47:11 GMT+0700
    """
    source_url: str | None = None
    saved_date: str | None = None

    for comment in soup.find_all(string=lambda t: isinstance(t, Comment)):
        text = comment.strip()
        if "SingleFile" not in text and "singlefile" not in text.lower():
            continue

        for line in text.splitlines():
            line = line.strip()
            if line.lower().startswith("url:"):
                source_url = line.split(":", 1)[1].strip()
            elif line.lower().startswith("saved date:"):
                saved_date = line.split(":", 1)[1].strip()

        # Only use the first matching comment
        break

    return source_url, saved_date


# ---------------------------------------------------------------------------
# Helper: noise detection
# ---------------------------------------------------------------------------


def _is_noise_line(line: str) -> bool:
    """Return True if *line* looks like CSS, JS, base64 data, etc."""
    stripped = line.strip()
    if not stripped:
        return False
    if len(stripped) < 3:
        return True
    if _NOISE_PATTERNS.search(stripped):
        return True
    # Very long lines with no spaces are likely encoded data
    if len(stripped) > 200 and " " not in stripped:
        return True
    return False


# ---------------------------------------------------------------------------
# Helper: normalise extracted text
# ---------------------------------------------------------------------------


def _normalize_text(raw_lines: list[str]) -> str:
    """Clean up *raw_lines* into readable, deduplicated text."""
    cleaned: list[str] = []

    for line in raw_lines:
        line = _WHITESPACE_RUN.sub(" ", line).strip()
        if not line:
            cleaned.append("")
            continue
        if _is_noise_line(line):
            continue
        cleaned.append(line)

    # Remove short lines that repeat excessively
    counter: Counter[str] = Counter(l for l in cleaned if l)
    total = max(len(cleaned), 1)
    deduplicated: list[str] = []
    for line in cleaned:
        if line and len(line) < 30 and counter[line] > 3 and counter[line] / total > 0.02:
            continue
        deduplicated.append(line)

    text = "\n".join(deduplicated)
    text = _BLANK_LINES.sub("\n\n", text).strip()
    return text


# ---------------------------------------------------------------------------
# Main public function
# ---------------------------------------------------------------------------


def parse_html_file(file_path: str) -> ParsedDocument:
    """Parse an HTML file and return a :class:`ParsedDocument`.

    Parameters
    ----------
    file_path:
        Path to the HTML file on disk.

    Raises
    ------
    FileNotFoundError
        If *file_path* does not exist.
    ValueError
        If no meaningful text could be extracted.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"HTML file not found: {file_path}")

    html = path.read_text(encoding="utf-8", errors="ignore")

    soup = BeautifulSoup(html, "html.parser")

    # --- Remove unwanted tags ------------------------------------------------
    for tag in soup.find_all(_REMOVE_TAGS):
        tag.decompose()

    # --- SingleFile metadata --------------------------------------------------
    source_url, saved_date = _extract_singlefile_metadata(soup)

    # --- Title ----------------------------------------------------------------
    title: str | None = None
    title_tag = soup.find("title")
    if title_tag and title_tag.get_text(strip=True):
        title = title_tag.get_text(strip=True)
    if not title:
        h1_tag = soup.find("h1")
        if h1_tag and h1_tag.get_text(strip=True):
            title = h1_tag.get_text(strip=True)
    if not title:
        title = path.stem

    # --- Extract readable text ------------------------------------------------
    raw_lines: list[str] = []

    # Collect all content tags but skip descendants already covered by a parent
    # content tag (e.g. <code> inside <pre>).
    content_tags = [
        t for t in soup.find_all(_CONTENT_TAGS)
        if not any(
            p.name in _CONTENT_TAGS and p is not t
            for p in t.parents
        )
    ]

    for tag in content_tags:
        text_content = tag.get_text(separator=" ", strip=True)
        if text_content:
            # Add an extra blank line before headings for readability
            if tag.name in {"h1", "h2", "h3", "h4"}:
                raw_lines.append("")
            raw_lines.append(text_content)

    text = _normalize_text(raw_lines)

    if not text:
        raise ValueError(f"No readable text extracted from: {file_path}")

    # --- Build metadata dict --------------------------------------------------
    metadata: dict = {
        "file_path": str(path.resolve()),
        "file_name": path.name,
    }
    if source_url:
        metadata["source_url"] = source_url
    if saved_date:
        metadata["saved_date"] = saved_date

    return ParsedDocument(
        title=title,
        source_url=source_url,
        saved_date=saved_date,
        text=text,
        metadata=metadata,
    )