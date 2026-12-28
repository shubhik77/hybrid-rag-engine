FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    HYBRID_RAG_HOST=0.0.0.0 \
    HYBRID_RAG_PORT=8000 \
    HYBRID_RAG_CORPUS_AUTOLOAD_DIR=/app/data/sample_corpus \
    HYBRID_RAG_STORAGE_BACKEND=sqlite \
    HYBRID_RAG_STORAGE_PATH=/app/data/hybrid_rag.db

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY data/sample_corpus ./data/sample_corpus
COPY scripts ./scripts

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir .

RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"

CMD ["uvicorn", "hybrid_rag.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
