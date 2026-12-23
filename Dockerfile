FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=10000 \
    USE_RERANKER=false \
    DISABLE_VECTORS=true

WORKDIR /app

# Unicode font for clean PDF export (INR symbol, em-dashes) on Linux
RUN apt-get update \
    && apt-get install -y --no-install-recommends fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

COPY src/ src/
COPY scripts/ scripts/
COPY data/sections_all_8_acts.jsonl data/sections_all_8_acts.jsonl
COPY data/samples/ data/samples/
COPY data/cases/ data/cases/

# Build SQLite store and zero-pickle JSON BM25 indexes (fits easily in 512MB free tier RAM)
RUN python scripts/ingest_law.py --all-acts --input data/sections_all_8_acts.jsonl --skip-vectors \
    && mkdir -p outputs/web

EXPOSE 10000

CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-10000} --workers 1 --threads 4 --timeout 180 'src.web.app:create_app()'"]
