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

## Deployment Limits (10-Point Reference)

Exact maximum limits for the current Docker + Render Free deployment (`Dockerfile`, `render.yaml`, `src/web/app.py`, `src/storage/`, `src/pipeline.py`, `src/llm/client.py`):

### Architecture Fundamentals (1–5)

| # | Area | Current Implementation | Max Limit (Current Deployment) |
| :--- | :--- | :--- | :--- |
| **1** | **Database Design** | SQLite `WAL` store (`data/processed/caseping.db`, **2.1 MB**, **1,582** sections / **1,494** active, **60** IPC↔BNS mappings) + preloaded thread-safe $O(1)$ RAM hash cache + **8** JSON compressed inverted BM25 indexes (**1.87 MB**). | Read-mostly static corpus inside container RAM/disk (**~10k–50k sections** within 512 MB RAM); no multi-tenant user/case database tables. |
| **2** | **Authentication & Security** | Signed session **CSRF**, bounded per-IP **sliding-window rate limiter** (`2,048` tracked IPs max), `2 MB` / `25`-page / `25,000`-char input caps, UUID-scoped `outputs/web/`, zero-pickle JSON BM25, safe error messages, optional `CASEPING_ACCESS_TOKEN`. | Single-node protection: **6 req/min** & **60 req/day** per IP (configurable via env), **open access** unless `CASEPING_ACCESS_TOKEN` is set; edge DDoS relies on host proxy. |
| **3** | **APIs & Backend Architecture** | Async REST API (`POST /api/analyze`, `GET /api/jobs/<id>`, `GET /healthz`) + SSR fallback (`POST /`), single-pass Aho-Corasick cue scan, `@lru_cache` (`128`) sub-section slicing, compact JSON prompts, **18** max candidates/Act (`<= 4` per LLM batch). | **4** active background analysis threads, **20** max in-flight jobs (`4` running + `16` queued; `429` above limit), **128** retained job status records, **180s** Gunicorn/polling window. |
| **4** | **Deployment & Cloud Infra** | Single `python:3.12-slim` Docker container (`gunicorn --workers 1 --threads 4 --timeout 180`), `DISABLE_VECTORS=true`, `USE_RERANKER=false`, `fonts-dejavu-core` PDF fonts, Render `plan: free` with `/healthz`. | **1** ephemeral container instance, **512 MB** RAM ceiling (BM25-only; Chroma vectors & cross-encoder reranker disabled in Docker), local disk wipes on restart/redeploy. |
| **5** | **Scalability & System Design** | Startup index preloading, **128-entry** SHA-256 LRU result cache, and shared $O(1)$ LLM cooldown router across Gemini & Groq models. | Cached/repeat cases: **<50 ms** (**0 LLM calls**, limited only by **1 worker × 4 threads** HTTP throughput). Uncached live analyses: gated by **4 workers** and your single free **Gemini / Groq API key** RPM/TPD quota; no multi-replica horizontal scaling. |

### Operational Limits (6–10)

| # | Dimension | Current Behavior & Max Limit |
| :--- | :--- | :--- |
| **6** | **Feature Execution Limits** | Max **2 MB** upload (`.txt`/`.pdf`), **25** PDF pages, **25,000** extracted/pasted characters per case, **18** retrieved sections evaluated per Act, and **`<= 11,500` chars / 4 sections** per LLM verification batch. |
| **7** | **Data Storage & Retention** | Statutes (`data/sections_all_8_acts.jsonl`), SQLite DB (**2.1 MB**), and JSON BM25 indexes (**1.87 MB**) are read-only in the image; web PDFs & debug logs in `outputs/web/` are capped at **100 files** / **1 hour TTL** (separate from CLI `outputs/`). |
| **8** | **Max Concurrent Capacity** | **4 parallel uncached LLM jobs** + **16 queued** (`20` in-flight cap; HTTP `429` beyond that), **6 req/min** per IP (`60/day`), **128** cached unique case outputs in RAM, and **4 Gunicorn HTTP threads** for `/`, `/healthz`, `/api/jobs/<id>`, and `/download/`. |
| **9** | **Security Boundaries** | Blocks path traversal, cross-user file overwrites/IDOR (UUID filenames), missing CSRF, oversized PDFs/text (413/400), `pickle` deserialization in web runtime, and stacktrace leaks. Maximum unauthenticated exposure: open analysis within per-IP rate limits unless `CASEPING_ACCESS_TOKEN` is enabled. |
| **10** | **Crash & Restart Recovery** | Container auto-recovers code, SQLite DB, and BM25 indexes from the Docker image via `/healthz`, and the UI retains the **last 1 finished note** in browser `localStorage`. Max server-side data lost on crash/redeploy: up to **20** in-flight jobs, **128** cached results, and up to **100** generated files in `outputs/web/`. |


