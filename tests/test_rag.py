"""Unit tests for chunking, retrieval, answering, and index persistence."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag_assistant import (  # noqa: E402
    Document,
    Retriever,
    chunk_documents,
    compose_answer,
    load_documents,
    tokenize,
)
from rag_assistant.documents import chunk_document  # noqa: E402

SAMPLE_DOCS = Path(__file__).resolve().parent.parent / "sample_docs"


def make_retriever() -> Retriever:
    docs = [
        Document(
            source="cats.txt",
            text="Cats sleep for long hours. A cat grooms itself carefully.",
        ),
        Document(
            source="finance.txt",
            text="Banks use models for credit scoring and fraud detection.",
        ),
        Document(
            source="education.txt",
            text="Teachers use AI tutoring to personalise learning for students.",
        ),
    ]
    return Retriever(chunk_documents(docs))


class TestTokenize(unittest.TestCase):
    def test_lowercases_and_drops_stopwords(self):
        self.assertEqual(tokenize("What is the BM25 Score?"), ["bm25", "score"])


class TestChunking(unittest.TestCase):
    def test_chunk_ids_carry_source_and_position(self):
        doc = Document(source="notes.txt", text="First para.\n\nSecond para.")
        chunks = chunk_document(doc)
        self.assertEqual(
            [c.chunk_id for c in chunks],
            ["notes.txt#chunk-001", "notes.txt#chunk-002"],
        )

    def test_long_paragraph_is_windowed_with_overlap(self):
        doc = Document(source="long.txt", text=" ".join(f"word{i}" for i in range(50)))
        chunks = chunk_document(doc, chunk_words=20, overlap_words=5)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c.text.split()) <= 20 for c in chunks))
        # Overlap: the tail of chunk 1 reappears at the head of chunk 2.
        self.assertIn(chunks[0].text.split()[-1], chunks[1].text.split()[:5])

    def test_invalid_overlap_rejected(self):
        doc = Document(source="x.txt", text="hello world")
        with self.assertRaises(ValueError):
            chunk_document(doc, chunk_words=10, overlap_words=10)


class TestRetrieval(unittest.TestCase):
    def test_bm25_ranks_relevant_chunk_first(self):
        results = make_retriever().search("credit scoring fraud", method="bm25")
        self.assertTrue(results)
        self.assertEqual(results[0].chunk.source, "finance.txt")
        self.assertGreater(results[0].score, 0)

    def test_tfidf_ranks_relevant_chunk_first(self):
        results = make_retriever().search("personalise learning students", method="tfidf")
        self.assertTrue(results)
        self.assertEqual(results[0].chunk.source, "education.txt")

    def test_no_match_returns_empty(self):
        self.assertEqual(make_retriever().search("quantum chromodynamics"), [])

    def test_unknown_method_rejected(self):
        with self.assertRaises(ValueError):
            make_retriever().search("cats", method="embeddings")


class TestAnswer(unittest.TestCase):
    def test_answer_is_cited(self):
        retriever = make_retriever()
        question = "How do banks use credit scoring?"
        answer = compose_answer(question, retriever.search(question))
        self.assertIn("[finance.txt#chunk-001]", answer)
        self.assertIn("credit scoring", answer.lower())

    def test_no_results_gives_honest_not_found(self):
        answer = compose_answer("anything", [])
        self.assertIn("No relevant passages", answer)


class TestIndexAndSampleDocs(unittest.TestCase):
    def test_index_round_trip(self):
        retriever = make_retriever()
        with tempfile.TemporaryDirectory() as tmp:
            path = retriever.save(Path(tmp) / "index.json")
            loaded = Retriever.load(path)
        self.assertEqual(len(loaded), len(retriever))
        self.assertEqual(
            loaded.search("credit scoring")[0].chunk.chunk_id,
            "finance.txt#chunk-001",
        )

    def test_sample_docs_load_and_answer(self):
        documents = load_documents(SAMPLE_DOCS)
        self.assertEqual(len(documents), 3)
        retriever = Retriever(chunk_documents(documents))
        question = "How does RAG reduce hallucination?"
        results = retriever.search(question)
        self.assertEqual(results[0].chunk.source, "rag_fundamentals.txt")
        self.assertIn("rag_fundamentals.txt#chunk-", compose_answer(question, results))


if __name__ == "__main__":
    unittest.main()
