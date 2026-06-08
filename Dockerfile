# GLiNER-only NER HTTP service (GET /tag).
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.6.17 /uv /usr/local/bin/uv

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1
ENV UV_LINK_MODE=copy
ENV VIRTUAL_ENV=/app/.venv
ENV PATH="/app/.venv/bin:${PATH}"

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen

COPY ner ./ner
COPY server.py ./

# NLTK data for optional enriched_product_type / WordNet path
RUN python -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True); nltk.download('wordnet', quiet=True); nltk.download('omw-1.4', quiet=True)"

# Default mount point for ONNX (empty until volume or init sync); avoids ModelNotFoundError on missing path.
RUN mkdir -p /models/gliner_ner/v0

ENV GLINER_NER_BASE_PATH=/models/gliner_ner
ENV GLINER_DEPLOYMENT_ID=v0
ENV PORT=8080
EXPOSE 8080

# Mount ONNX weights to GLINER_NER_BASE_PATH/<GLINER_DEPLOYMENT_ID>/ (e.g. v0/config.json)
CMD ["gunicorn", "server:app", "-k", "uvicorn.workers.UvicornWorker", "-b", "0.0.0.0:8080", "--workers", "1", "--timeout", "120"]
