FROM ghcr.io/astral-sh/uv:0.13.0 AS uv
FROM python:3.13-slim-bookworm
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_LINK_MODE=copy UV_NO_CACHE=1 PATH="/app/.venv/bin:${PATH}" OMP_NUM_THREADS=2
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY README.md ./
COPY src src
RUN uv sync --locked --no-dev
COPY data/manifest.csv data/
COPY data/raw data/raw
ENV HF_HOME=/opt/huggingface
RUN python -m de_rag_assistant.ingestion && python -m de_rag_assistant.chunking && python -m de_rag_assistant.indexing
# Détecteur de questions hors corpus : entraîné sur les questions étiquetées, à côté de l'index.
COPY data/eval/questions.jsonl data/eval/scope_questions.jsonl data/eval/
RUN python -m de_rag_assistant.scope train
ENV HF_HUB_OFFLINE=1
COPY tests tests
COPY web web
CMD ["python", "-m", "de_rag_assistant.demo"]
