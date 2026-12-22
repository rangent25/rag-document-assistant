"""Document loading and chunking.

Supports plain-text formats (.txt, .md) with the standard library only.
PDF support is optional: if ``pypdf`` is installed (see
``requirements-optional.txt``), ``.pdf`` files are read as well. Without it,
PDF files are skipped with a clear warning instead of failing the run.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

TEXT_SUFFIXES = {".txt", ".md", ".markdown"}
PDF_SUFFIXES = {".pdf"}


@dataclass(frozen=True)
class Chunk:
    """One retrievable passage from a source document."""

    chunk_id: str  # e.g. "ai_in_education.txt#chunk-002"
    source: str  # file name the chunk came from
    text: str
    index: int  # 0-based position within its source file

    @property
    def citation(self) -> str:
        return f"[{self.chunk_id}]"

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "text": self.text,
            "index": self.index,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Chunk":
        return cls(
            chunk_id=data["chunk_id"],
            source=data["source"],
            text=data["text"],
            index=int(data["index"]),
        )


@dataclass
class Document:
    source: str
    text: str
    path: Path = field(default_factory=lambda: Path("."))


def _read_pdf(path: Path) -> str | None:
    """Extract text from a PDF if the optional pypdf package is present."""
    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]
    except ImportError:
        print(
            f"warning: skipping {path.name}: PDF support needs the optional "
            "'pypdf' package (pip install -r requirements-optional.txt), "
            "or supply the document as extracted .txt text.",
            file=sys.stderr,
        )
        return None
    reader = PdfReader(str(path))
    pages = [(page.extract_text() or "") for page in reader.pages]
    return "\n\n".join(pages)


def load_documents(directory: str | Path) -> list[Document]:
    """Load every supported document in *directory* (non-recursive)."""
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"document directory not found: {root}")
    if root.is_file():
        files = [root]
    else:
        files = sorted(p for p in root.iterdir() if p.is_file())

    documents: list[Document] = []
    for path in files:
        suffix = path.suffix.lower()
        if suffix in TEXT_SUFFIXES:
            text = path.read_text(encoding="utf-8", errors="replace")
        elif suffix in PDF_SUFFIXES:
            text = _read_pdf(path)
            if text is None:
                continue
        else:
            continue  # ignore unrelated files (images, .DS_Store, ...)
        if text.strip():
            documents.append(Document(source=path.name, text=text, path=path))
    return documents


def _paragraphs(text: str) -> list[str]:
    parts = re.split(r"\n\s*\n", text)
    return [re.sub(r"\s+", " ", p).strip() for p in parts if p.strip()]


def chunk_document(
    document: Document, chunk_words: int = 120, overlap_words: int = 30
) -> list[Chunk]:
    """Split a document into overlapping, word-bounded chunks.

    Paragraphs are kept whole when they fit; longer paragraphs are windowed
    with overlap so a fact straddling a boundary stays retrievable.
    """
    if chunk_words <= 0:
        raise ValueError("chunk_words must be positive")
    if not 0 <= overlap_words < chunk_words:
        raise ValueError("overlap_words must be >= 0 and < chunk_words")

    pieces: list[str] = []
    for paragraph in _paragraphs(document.text):
        words = paragraph.split()
        if len(words) <= chunk_words:
            pieces.append(paragraph)
            continue
        step = chunk_words - overlap_words
        for start in range(0, len(words), step):
            pieces.append(" ".join(words[start : start + chunk_words]))
            if start + chunk_words >= len(words):
                break

    return [
        Chunk(
            chunk_id=f"{document.source}#chunk-{i + 1:03d}",
            source=document.source,
            text=piece,
            index=i,
        )
        for i, piece in enumerate(pieces)
    ]


def chunk_documents(
    documents: list[Document], chunk_words: int = 120, overlap_words: int = 30
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(chunk_document(document, chunk_words, overlap_words))
    return chunks
