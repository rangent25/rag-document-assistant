#!/usr/bin/env python3
"""Standalone demo: index the sample documents and answer three questions.

Equivalent to ``python -m rag_assistant demo``; kept as a script so the
project can be tried with a single ``python demo.py``.
"""

from rag_assistant.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["demo"]))
