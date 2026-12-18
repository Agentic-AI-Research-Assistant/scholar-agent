# syntax=docker/dockerfile:1
#
# Scholar Agent: the web app with every model and the corpus inside.
# The OpenAI key is NOT in the image: pass it when you start a container.
#
# Prepare the host first (weights and corpus): python -m scripts.setup
#
#   docker build -t scholar-agent:gpu .                              # NVIDIA GPU (large image)
#   docker build -t scholar-agent:cpu --build-arg TORCH_VARIANT=cpu .  # CPU only, much smaller
#
# Details: DOCKER.md

FROM python:3.10-slim

ARG TORCH_VARIANT=cuda
ARG TORCH_VERSION=2.14.1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

WORKDIR /app
RUN useradd --create-home --uid 1000 appuser

# A current pip: the one in the base image rejects some wheels' metadata
RUN pip install --upgrade pip

# PyTorch first, in its own layer, so code changes don't reinstall it.
# The CPU build comes from PyTorch's CPU index ('+cpu'), while its own
# dependencies (typing-extensions, sympy, ...) still come from PyPI.
RUN if [ "$TORCH_VARIANT" = "cpu" ]; then \
        pip install "torch==${TORCH_VERSION}+cpu" \
            --index-url https://download.pytorch.org/whl/cpu \
            --extra-index-url https://pypi.org/simple; \
    else \
        pip install "torch==${TORCH_VERSION}"; \
    fi

COPY requirements.txt .
RUN pip install -r requirements.txt \
 && python -c "import torch, transformers, langgraph, streamlit, pandas, sklearn, numpy; print('libraries ok')"

# Code, weights and corpus (see .dockerignore for what is left out)
COPY --chown=appuser:appuser . .

# Fail the build early if anything is missing, or if a secret slipped in
RUN test ! -e .env || (echo "ERROR: .env must not be in the image" && exit 1) \
 && test -f data/processed/corpus.jsonl || (echo "ERROR: corpus missing: run python -m scripts.setup" && exit 1) \
 && ls -d weights/extraction/*/model > /dev/null \
 && test -f weights/retrieval/config.json \
 && test -f weights/verification/config.json \
 && test -f verification/infer.py \
 && chmod +x docker/entrypoint.sh

USER appuser
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

ENTRYPOINT ["/app/docker/entrypoint.sh"]