"""Command-line interface.

Examples:
    python -m rag_assistant demo
    python -m rag_assistant index --docs sample_docs --index index.json
    python -m rag_assistant query "How does RAG reduce hallucination?" --docs sample_docs
    python -m rag_assistant query "What is BM25?" --index index.json --top-k 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .answer import compose_answer
from .documents import chunk_documents, load_documents
from .retrieval import Retriever

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOCS = PROJECT_ROOT / "sample_docs"
DEFAULT_INDEX = Path("index.json")

DEMO_QUESTIONS = [
    "How does retrieval-augmented generation reduce hallucination?",
    "How can AI support personalised learning for students?",
    "What risks should banks consider when using AI for credit decisions?",
]


def build_retriever(docs: str | Path) -> Retriever:
    documents = load_documents(docs)
    if not documents:
        raise SystemExit(f"error: no readable .txt/.md/.pdf documents found in {docs}")
    return Retriever(chunk_documents(documents))


def _print_answer(question: str, retriever: Retriever, top_k: int, method: str) -> None:
    results = retriever.search(question, top_k=top_k, method=method)
    print(f"Q: {question}\n")
    print(compose_answer(question, results))
    if results:
        print("\nSources:")
        for result in results:
            print(f"  {result.chunk.citation}  score={result.score:.3f}  ({method})")
    print()


def cmd_index(args: argparse.Namespace) -> int:
    retriever = build_retriever(args.docs)
    saved = retriever.save(args.index)
    sources = sorted({c.source for c in retriever.chunks})
    print(f"Indexed {len(retriever)} chunks from {len(sources)} document(s):")
    for source in sources:
        count = sum(1 for c in retriever.chunks if c.source == source)
        print(f"  {source}: {count} chunk(s)")
    print(f"Index written to {saved}")
    return 0


def _retriever_for_query(args: argparse.Namespace) -> Retriever:
    if args.index and Path(args.index).exists():
        return Retriever.load(args.index)
    if args.index and not args.docs:
        raise SystemExit(f"error: index file not found: {args.index}")
    return build_retriever(args.docs or DEFAULT_DOCS)


def cmd_query(args: argparse.Namespace) -> int:
    retriever = _retriever_for_query(args)
    _print_answer(args.question, retriever, args.top_k, args.method)
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    retriever = build_retriever(args.docs or DEFAULT_DOCS)
    print(
        f"RAG Document Assistant demo — {len(retriever)} chunks indexed "
        f"from {args.docs or DEFAULT_DOCS} (method: {args.method})\n"
    )
    for question in DEMO_QUESTIONS:
        _print_answer(question, retriever, args.top_k, args.method)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-assistant",
        description=(
            "Ask questions over local documents with BM25/TF-IDF retrieval "
            "and cited, extractive answers. No API keys required."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="index a folder of documents to JSON")
    p_index.add_argument("--docs", default=str(DEFAULT_DOCS), help="document folder")
    p_index.add_argument("--index", default=str(DEFAULT_INDEX), help="output index file")
    p_index.set_defaults(func=cmd_index)

    p_query = sub.add_parser("query", help="ask a question")
    p_query.add_argument("question", help="the question to answer")
    p_query.add_argument("--docs", default=None, help="document folder (built on the fly)")
    p_query.add_argument("--index", default=None, help="saved index file to query")
    p_query.add_argument("--top-k", type=int, default=3, help="chunks to retrieve")
    p_query.add_argument("--method", choices=("bm25", "tfidf"), default="bm25")
    p_query.set_defaults(func=cmd_query)

    p_demo = sub.add_parser("demo", help="run demo questions over the sample docs")
    p_demo.add_argument("--docs", default=None, help="document folder (default: sample_docs)")
    p_demo.add_argument("--top-k", type=int, default=3, help="chunks to retrieve")
    p_demo.add_argument("--method", choices=("bm25", "tfidf"), default="bm25")
    p_demo.set_defaults(func=cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
