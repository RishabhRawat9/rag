"""DOCX file reader implementation.

Reads a Word .docx into a structured `DocumentStructure` IR. Because DOCX
paragraphs carry an explicit style (`paragraph.style.name`), heading levels
are detected reliably when the author used Word's built-in heading styles.
Paragraphs without a recognised heading style become `PARAGRAPH` blocks;
tables become `TABLE` blocks. DOCX has no page concept, so `page` stays
None throughout.

Also detects implicit headings from text patterns (numbered sections like
"1. Title", "2.1 Subsection", "3.1.1 Detail") for documents that don't use
Word's heading styles.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

from .base import DocumentReader
from .structure import Block, BlockType, DocumentStructure

if TYPE_CHECKING:
    from docx.text.paragraph import Paragraph
    from docx.table import Table
    from docx.document import Document as DocumentType

# "Heading 1" -> 1, "Heading 2" -> 2, ... Also tolerate localized/renamed
# styles by checking the style name starts with "Heading" + a number.
_HEADING_RE = re.compile(r"^Heading\s+(\d+)$", re.IGNORECASE)

# Implicit heading pattern: "1. Title", "2.1 Subsection", "3.1.1 Detail"
# Matches numbered sections at start of paragraph (after optional whitespace)
# Heuristics to avoid false positives on numbered list items:
# - Heading text should be reasonably short (< 120 chars)
# - Should look like a title (Title Case or UPPERCASE, not sentence case)
# - Should NOT start with common sentence starters (if, when, the, a, an, this, that)
_IMPLICIT_HEADING_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)*)[\.\s]+(.+)$"
)

# Common sentence starters that indicate a list item, not a heading
_SENTENCE_STARTERS = {
    "if", "when", "then", "the", "a", "an", "this", "that", "these", "those",
    "in", "on", "at", "for", "to", "by", "with", "from", "as", "is", "was",
    "are", "were", "be", "been", "being", "have", "has", "had", "do", "does",
    "did", "will", "would", "could", "should", "may", "might", "must", "can",
    "shall", "it", "we", "you", "they", "he", "she", "i"
}


def _looks_like_heading(text: str) -> bool:
    """Heuristic: does the text look like a section heading (title) vs a sentence?"""
    if len(text) > 120:
        return False
    # Check first word (lowercased)
    first_word = text.split()[0].lower().strip(".,;:")
    if first_word in _SENTENCE_STARTERS:
        return False
    # Title Case or UPPERCASE heuristic: at least 50% of words start with uppercase
    words = [w for w in text.split() if w]
    if not words:
        return False
    uppercase_start = sum(1 for w in words if w[0].isupper())
    return uppercase_start / len(words) >= 0.5


def iter_block_items(parent: "DocumentType"):
    """Iterate over body-level Paragraph and Table objects in document order.

    Unlike ``doc.paragraphs`` and ``doc.tables`` which expose each type
    separately and lose interleaving order, this walks the XML body children
    directly and wraps each element into the appropriate python-docx object.
    """
    from docx.text.paragraph import Paragraph
    from docx.table import Table

    parent_element = parent.element.body
    for child in parent_element.iterchildren():
        if child.tag.endswith("}p"):
            yield Paragraph(child, parent)
        elif child.tag.endswith("}tbl"):
            yield Table(child, parent)


class DocxReader(DocumentReader):
    """Reader for Microsoft Word DOCX files using python-docx."""

    def read(self, file_path: Path) -> DocumentStructure:
        """Read a DOCX file and return it as a structured IR."""
        from docx import Document

        doc = Document(file_path)

        blocks: list[Block] = []

        from docx.text.paragraph import Paragraph
        from docx.table import Table

        for item in iter_block_items(doc):
            if isinstance(item, Paragraph):
                block = self._block_from_paragraph(item)
                if block is not None:
                    blocks.append(block)
            elif isinstance(item, Table):
                blocks.append(self._block_from_table(item))

        return DocumentStructure(
            source=str(file_path),
            doc_type="docx",
            blocks=blocks,
        )

    def _block_from_paragraph(self, paragraph) -> Block | None:
        """Convert a python-docx paragraph into a `Block`, or skip it.

        Returns None for empty paragraphs (skip). Heading styles are mapped
        to `HEADING` blocks with a numeric `level`; everything else becomes
        a `PARAGRAPH` block.
        """
        text = paragraph.text.strip()
        if not text:
            return None

        style_name = (paragraph.style.name or "") if paragraph.style else ""
        heading_match = _HEADING_RE.match(style_name)

        if heading_match:
            return Block(
                type=BlockType.HEADING,
                text=text,
                level=int(heading_match.group(1)),
                extra={"style": style_name},
            )

        # Try implicit heading detection for documents without Word heading styles
        implicit_match = _IMPLICIT_HEADING_RE.match(text)
        if implicit_match:
            level = len(implicit_match.group(1).split("."))
            heading_text = implicit_match.group(2).strip()
            if _looks_like_heading(heading_text):
                return Block(
                    type=BlockType.HEADING,
                    text=heading_text,
                    level=level,
                    extra={"style": "implicit", "raw_text": text},
                )

        # List styles typically start with "List" (e.g. "List Bullet").
        if style_name.lower().startswith("list"):
            return Block(
                type=BlockType.LIST_ITEM,
                text=text,
                extra={"style": style_name},
            )

        return Block(
            type=BlockType.PARAGRAPH,
            text=text,
            extra={"style": style_name} if style_name else {},
        )

    def _block_from_table(self, table) -> Block:
        """Convert a python-docx table into a `TABLE` block."""
        rows: list[list[str]] = []
        for row in table.rows:
            rows.append(
                [cell.text.strip() for cell in row.cells]
            )
        return Block(
            type=BlockType.TABLE,
            text="\n".join(" | ".join(r) for r in rows),
            rows=rows,
        )

    def supported_extensions(self) -> list[str]:
        """Return supported DOCX file extensions.

        Note: .doc (legacy Word) is NOT supported by python-docx. Use
        antiword, textract, or convert to .docx first.
        """
        return [".docx"]