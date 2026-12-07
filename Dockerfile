# syntax=docker/dockerfile:1
# Multi-arch (linux/arm64 + linux/amd64) Dockerfile for EuroTransit Agent.
# Build for an ARM64 Linux home server:
#   docker buildx build --platform linux/arm64 -t euro-transit-agent:latest .

FROM python:3.12-slim AS runtime

# Copy the official multi-arch `uv` binary (supports linux/arm64 and linux/amd64).
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PORT=8000

WORKDIR /app

# Install production dependencies first for optimal Docker layer caching.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Copy application source code.
COPY src ./src

# Run as a non-root user for home-server security hygiene.
RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

CMD ["uv", "run", "--no-dev", "uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
