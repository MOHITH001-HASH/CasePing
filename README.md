# CasePing: From Case File to Applicable Sections

CasePing is a replaceable-law RAG assistant for **criminal**, **civil**, and **family** case files. It determines applicable statutes deterministically from case metadata and dates, retrieves candidate sections via hybrid BM25 + semantic search, verifies each candidate against extracted facts with verbatim quote checks, and exports a lawyer-review PDF case note.

> **Disclaimer:** Output is a list of suggested sections for human legal review. It is **not** legal advice.

## Project Structure

- `data/` — One canonical section corpus at `data/sections_all_8_acts.jsonl`, plus the source folders `criminal/`, `civil/`, `family/`, and `extra/`; case fixtures and synthetic-law fixtures remain separate. See [data/README.md](data/README.md).
- `src/` — Core package (PDF cleaning & ingestion, SQLite/BM25/Chroma storage, multi-path hybrid retrieval + reranking, LLM extraction/verification, deterministic guardrails & status notes, IPC↔BNS mapping, PDF export, Flask UI).
- `scripts/` — CLI tools (`ingest_law.py`, `run_case.py`, `evaluate.py`).
- `tests/` — Automated tests for law selection, family clarification, PDF cleaning/chunking, guardrails, and thin-slice pipelines.

## Quick Setup

1. Create a virtual environment and install dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and add `GEMINI_API_KEY` (and optional `GROQ_API_KEY`).
3. Place collected PDFs in `data/criminal/`, `data/civil/`, `data/family/`, and `data/extra/` per [data/README.md](data/README.md).
4. Ingest statutes (example: BNS and IPC):
   ```powershell
   python scripts/ingest_law.py --act BNS --input data/criminal/bns_2023.pdf
   python scripts/ingest_law.py --act IPC --input data/criminal/ipc_1860.pdf
   ```
5. Run tests:
   ```powershell
   python -m unittest discover -s tests -v
   ```

