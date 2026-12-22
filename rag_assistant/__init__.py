"""RAG Document Assistant: cited question answering over local documents."""

from .answer import compose_answer
from .documents import Chunk, Document, chunk_documents, load_documents
from .retrieval import Retriever, SearchResult, tokenize

__all__ = [
    "Chunk",
    "Document",
    "Retriever",
    "SearchResult",
    "chunk_documents",
    "compose_answer",
    "load_documents",
    "tokenize",
]

__version__ = "1.0.0"
