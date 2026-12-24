# syntax=docker/dockerfile:1.7
# Production multi-stage Dockerfile for FinRAG-Eval Lab
# - Stage 1 (builder): installs CPU-only PyTorch (~2 GB smaller than CUDA),
#   slim runtime deps, and spaCy en_core_web_sm inside an isolated virtualenv.
# - Stage 2 (runtime): runs as non-root UID 10001 with dynamic $PORT support
#   (works locally on 8000, Cloud Run on 8080, HF Spaces on 7860, Kubernetes).

# -------------------------
# Stage 1: Dependency Build
# -------------------------
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VENV_PATH=/opt/venv

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv "${VENV_PATH}"
ENV PATH="${VENV_PATH}/bin:${PATH}"

COPY requirements-deploy.txt .

# Install CPU-only PyTorch first so sentence-transformers does not pull CUDA wheels
RUN pip install --upgrade pip \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements-deploy.txt \
    && python -m spacy download en_core_web_sm

# -------------------------
# Stage 2: Minimal Runtime
# -------------------------
FROM python:3.11-slim AS runtime

ARG PREBUILD_INDEX=0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ENVIRONMENT=production \
    PORT=8000 \
    VENV_PATH=/opt/venv \
    PATH="/opt/venv/bin:${PATH}" \
    HF_HOME=/app/.cache/huggingface \
    TOKENIZERS_PARALLELISM=false

# Create dedicated non-root user & group
RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup --shell /usr/sbin/nologin --create-home appuser

WORKDIR /app

# Copy isolated virtualenv from builder
COPY --from=builder /opt/venv /opt/venv

# Copy only runtime application code, prompts, processed filings, and golden datasets
COPY api ./api
COPY config ./config
COPY src ./src
COPY evals ./evals
COPY scripts ./scripts
COPY data/processed ./data/processed
COPY data/golden ./data/golden
COPY results ./results

RUN mkdir -p /app/vectorstores /app/logs /app/.cache/huggingface \
    && chown -R appuser:appgroup /app

USER appuser

# Optional: set --build-arg PREBUILD_INDEX=1 to embed v3_table_fixed into the image
# (recommended for Cloud Run / HF Spaces cold starts). Leave 0 for fast CI builds.
RUN if [ "${PREBUILD_INDEX}" = "1" ]; then \
        python scripts/bootstrap_index.py --collection v3_table_fixed; \
    fi

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=5)" || exit 1

# Auto-bootstraps v3_table_fixed if missing, then launches Uvicorn on dynamic $PORT
CMD ["sh", "-c", "python scripts/bootstrap_index.py --collection v3_table_fixed && exec python -m uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
