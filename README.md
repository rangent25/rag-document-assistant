# RAG Document Assistant

Ask questions over your own local documents and get answers with citations
back to the exact source file and chunk — with **no API keys, no paid
services, and no third-party dependencies**. Retrieval (BM25 / TF-IDF) and
answer composition are implemented from scratch using only the Python
standard library, so the whole retrieval-augmented generation (RAG) pipeline
is readable, testable, and runs anywhere Python 3.10+ runs.

## Overview

Most RAG demos hide the interesting parts behind a hosted embedding API and
a vector database. This project takes the opposite approach: it implements
the core pipeline transparently —

1. **Load** documents (`.txt` / `.md`, plus `.pdf` via an optional package).
2. **Chunk** them into overlapping, word-bounded passages, each with a stable
   id such as `ai_in_education.txt#chunk-002`.
3. **Index** the chunks with lexical statistics (document frequencies,
   average length).
4. **Retrieve** the best-matching chunks for a question with BM25 (default)
   or TF-IDF cosine similarity.
5. **Answer** extractively: the most relevant sentences from the retrieved
   chunks, each followed by its citation. If nothing matches, the assistant
   says so instead of guessing.

Because answers are assembled from source sentences with citations, every
statement can be verified against the original document — a useful property
for course materials, policy documents, and research notes.

## Features

- **Zero required dependencies** — pure Python standard library; no API keys.
- **Two rankers from scratch** — Okapi BM25 and TF-IDF cosine, selectable
  with `--method bm25|tfidf`.
- **Cited answers** — every answer sentence carries a
  `[source_file#chunk-NNN]` citation, plus a scored source list.
- **Honest "not found"** — questions with no matching passages return a
  clear no-results message rather than a fabricated answer.
- **Persistent index** — `index` writes a JSON index you can query later
  without re-reading the documents.
- **Optional PDF support** — install `pypdf` from
  `requirements-optional.txt` to index `.pdf` files directly; otherwise
  supply PDF-extracted text as `.txt` (PDFs are skipped with a warning).
- **Sample corpus included** — three short original documents on RAG
  fundamentals, AI in education, and AI in finance.
- **Tested** — 12 `unittest` tests covering chunking, both rankers, cited
  answers, index round-tripping, and the sample corpus.

## Quickstart

```bash
git clone <this-repository>
cd rag-document-assistant

# No installation step is needed (standard library only).
python -m rag_assistant demo --docs sample_docs
```

Optional, only if you want to index PDFs directly:

```bash
pip install -r requirements-optional.txt
```

## Example usage

### Demo over the sample documents

```bash
python -m rag_assistant demo --docs sample_docs
```

```text
RAG Document Assistant demo — 15 chunks indexed from sample_docs (method: bm25)

Q: How does retrieval-augmented generation reduce hallucination?

RAG reduces hallucination because the answer is constrained by retrieved text. [rag_fundamentals.txt#chunk-004] RAG does not eliminate errors: if retrieval returns the wrong passages, or if the source documents themselves are outdated, the answer can still mislead. [rag_fundamentals.txt#chunk-004] Good chunking, careful ranking, and honest "not found" responses matter as much as the generation model. [rag_fundamentals.txt#chunk-004] Retrieval-augmented generation, usually shortened to RAG, is a pattern for answering questions with a language model that first looks up relevant passages from a trusted document collection. [rag_fundamentals.txt#chunk-002]

Sources:
  [rag_fundamentals.txt#chunk-001]  score=5.567  (bm25)
  [rag_fundamentals.txt#chunk-004]  score=4.979  (bm25)
  [rag_fundamentals.txt#chunk-002]  score=3.323  (bm25)

Q: How can AI support personalised learning for students?

AI can support personalised learning by adapting practice questions, explanations, and pacing to each student's current understanding. [ai_in_education.txt#chunk-002] Access also matters: if only some students can afford premium tools, AI can widen existing gaps instead of narrowing them. [ai_in_education.txt#chunk-004] Students need clear guidance on when AI assistance is permitted, and colleges must ensure that personal data sent to external services is protected. [ai_in_education.txt#chunk-004] Banks and fintech firms use AI for credit scoring, fraud detection, customer support, and document processing. [ai_in_finance.txt#chunk-002]

Sources:
  [ai_in_education.txt#chunk-002]  score=8.141  (bm25)
  [ai_in_education.txt#chunk-004]  score=4.837  (bm25)
  [ai_in_finance.txt#chunk-002]  score=3.639  (bm25)

Q: What risks should banks consider when using AI for credit decisions?

Credit decisions carry special risks. [ai_in_finance.txt#chunk-003] Banks must therefore test models for disparate impact, keep explanations for declined applications, and give customers a route to human review. [ai_in_finance.txt#chunk-003] Banks and fintech firms use AI for credit scoring, fraud detection, customer support, and document processing. [ai_in_finance.txt#chunk-002] Institutions adopting AI in education should address academic integrity, data privacy, and equitable access. [ai_in_education.txt#chunk-004]

Sources:
  [ai_in_finance.txt#chunk-003]  score=7.577  (bm25)
  [ai_in_finance.txt#chunk-002]  score=4.972  (bm25)
  [ai_in_education.txt#chunk-004]  score=3.840  (bm25)
```

### Ask your own question

```bash
python -m rag_assistant query "What is BM25 useful for?" --docs sample_docs --top-k 2
```

```text
Q: What is BM25 useful for?

Lexical retrieval remains useful even in the embedding era. [rag_fundamentals.txt#chunk-005] BM25 rewards rare query terms, normalises for document length, and needs no training data or GPU. [rag_fundamentals.txt#chunk-005] For small, well-structured collections such as course notes, policy documents, and research summaries, BM25 with cited extractive answers is a transparent and inexpensive baseline before adding vector search or a large language model. [rag_fundamentals.txt#chunk-005] Second, the chunks are indexed, either with lexical methods such as BM25 and TF-IDF or with vector embeddings from a neural model. [rag_fundamentals.txt#chunk-003]

Sources:
  [rag_fundamentals.txt#chunk-005]  score=4.384  (bm25)
  [rag_fundamentals.txt#chunk-003]  score=1.399  (bm25)
```

### Index once, query many times

```bash
python -m rag_assistant index --docs sample_docs --index index.json
python -m rag_assistant query "How do banks use AI?" --index index.json
python -m rag_assistant query "How do banks use AI?" --docs my_notes --method tfidf
```

Point `--docs` at any folder of `.txt` / `.md` files (or `.pdf` with the
optional dependency) to ask questions over your own material. `app.py` and
`demo.py` are convenience entry points for the same CLI:

```bash
python app.py query "What is RAG?" --docs sample_docs
python demo.py
```

### Run the tests

```bash
python -m unittest discover -s tests -v
```

## Tech stack

| Component | Choice |
|---|---|
| Language | Python 3.10+ (standard library only) |
| Retrieval | Okapi BM25 and TF-IDF cosine, implemented from scratch |
| Answering | Extractive sentence selection with per-sentence citations |
| CLI | `argparse` subcommands: `index`, `query`, `demo` |
| Index format | JSON |
| Tests | `unittest` |
| Optional | `pypdf` for direct PDF ingestion (`requirements-optional.txt`) |

## Project structure

```text
rag-document-assistant/
├── README.md
├── LICENSE
├── requirements.txt            # empty by design: standard library only
├── requirements-optional.txt   # pypdf, only for direct PDF indexing
├── app.py                      # convenience CLI entry point
├── demo.py                     # one-command demo over sample_docs/
├── rag_assistant/
│   ├── __init__.py             # public API
│   ├── __main__.py             # python -m rag_assistant
│   ├── cli.py                  # argparse CLI: index / query / demo
│   ├── documents.py            # loading (.txt/.md/.pdf) and chunking
│   ├── retrieval.py            # tokenisation, BM25, TF-IDF, JSON index
│   └── answer.py               # extractive cited-answer composition
├── sample_docs/
│   ├── rag_fundamentals.txt
│   ├── ai_in_education.txt
│   └── ai_in_finance.txt
└── tests/
    └── test_rag.py
```

## Limitations and future work

- **Lexical matching only.** BM25/TF-IDF match words, not meaning:
  "automobile" will not match "car", and there is no stemming yet
  ("student" vs "students"). Synonym expansion or light stemming would help.
- **Extractive answers.** Sentences are quoted, not synthesised, so answers
  can read as a list of relevant statements. The natural next step is an
  optional LLM generation layer that receives the same retrieved chunks and
  must cite them — `compose_answer` is the single seam to replace.
- **In-memory index.** Fine for thousands of chunks; a large corpus would
  want an inverted index on disk or a vector store, plus hybrid
  lexical + embedding retrieval with re-ranking.
- **Flat document folder.** Loading is non-recursive and ignores document
  metadata (titles, dates, authors); recursive loading with metadata filters
  is a planned extension.
- **Evaluation.** A small labelled question set with recall@k / MRR would
  let chunking and ranking changes be measured rather than eyeballed.

## Author

**Madhusoodhanan Kizhakkeyppath**
AI & Data Science Educator | Generative AI, RAG & Agentic AI | DBA (AI) Researcher

- LinkedIn: https://www.linkedin.com/in/madhusoodhanan-k-706a21344/

## License

MIT — see [LICENSE](LICENSE).
