# Base image
ARG BASE_IMAGE=ghcr.io/meta-pytorch/openenv-base:latest
FROM ${BASE_IMAGE} AS builder

WORKDIR /app

# Install git (needed for dependencies sometimes)
RUN apt-get update && \
    apt-get install -y --no-install-recommends git && \
    rm -rf /var/lib/apt/lists/*

# Copy project
COPY . /app/env
WORKDIR /app/env

# Install uv if not present
RUN if ! command -v uv >/dev/null 2>&1; then \
    curl -LsSf https://astral.sh/uv/install.sh | sh && \
    mv /root/.local/bin/uv /usr/local/bin/uv && \
    mv /root/.local/bin/uvx /usr/local/bin/uvx; \
    fi

# 🔥 Increase timeout (your fix)
ENV UV_HTTP_TIMEOUT=120

# Install dependencies
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ -f uv.lock ]; then \
    uv sync --frozen --no-install-project --no-editable; \
    else \
    uv sync --no-install-project --no-editable; \
    fi

RUN --mount=type=cache,target=/root/.cache/uv \
    if [ -f uv.lock ]; then \
    uv sync --frozen --no-editable; \
    else \
    uv sync --no-editable; \
    fi

# =========================
# Runtime image
# =========================
FROM ${BASE_IMAGE}

WORKDIR /app

# Copy virtual env
COPY --from=builder /app/env/.venv /app/.venv

# Copy app code
COPY --from=builder /app/env /app/env

# Activate venv
ENV PATH="/app/.venv/bin:$PATH"

# Python path
ENV PYTHONPATH="/app/env:$PYTHONPATH"

# Enable UI
ENV ENABLE_WEB_INTERFACE=true

# Health check
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# 🔥 IMPORTANT: Wait for DB before starting
CMD ["sh", "-c", "sleep 5 && cd /app/env && uvicorn server.app:app --host 0.0.0.0 --port 8000"]