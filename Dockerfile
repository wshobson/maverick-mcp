# Dockerfile for Maverick-MCP
# Python-only MCP server
#
# The builder and runtime stages share a base image, so the venv's
# interpreter symlinks (/usr/local/bin/python3.12) resolve in both. The
# builder installs the locked dependencies with uv; the runtime stage copies
# only the finished venv, so it carries no uv and no build toolchain. Every
# locked package ships a Linux wheel, so neither stage needs a compiler.

# A named stage, because Dependabot reads FROM lines but not COPY --from.
FROM ghcr.io/astral-sh/uv:0.14.0 AS uv

FROM python:3.12-slim AS builder

COPY --from=uv /uv /bin/uv

# UV_COMPILE_BYTECODE writes .pyc files at build time: the runtime venv is
# read-only and PYTHONDONTWRITEBYTECODE is set, so without them every start
# would compile pandas, vectorbt, and the rest from source.
ENV UV_PROJECT_ENVIRONMENT=/app/.venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

WORKDIR /app

# Install the dependencies first, without the project, so this layer stays
# cached until pyproject.toml or uv.lock changes. Ships the backtesting and
# research extras so the image has the full tool surface out of the box;
# drop --extra backtesting --extra research for a smaller, core-only image.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-editable --no-install-project \
    --extra backtesting --extra research

# Then install the project itself as a regular (non-editable) package.
# README.md is copied here, not above, because the package metadata needs
# it and a README edit must not invalidate the dependency layer.
COPY README.md LICENSE ./
COPY maverick ./maverick
RUN uv sync --frozen --no-dev --no-editable --extra backtesting --extra research


FROM python:3.12-slim

# MCP registry identity label (Docker MCP Catalog / GHCR discovery)
LABEL io.modelcontextprotocol.server.name="io.github.wshobson/maverick-mcp"

# The runtime user owns /data for persistent databases and /app for its
# working directory. The installed virtual environment remains root-owned.
RUN groupadd -g 1000 maverick && \
    useradd -u 1000 -g maverick -s /bin/sh -m maverick && \
    install -d -o maverick -g maverick /app /data

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DATABASE_URL=sqlite:////data/maverick.db \
    CACHE_SQLITE_PATH=/data/maverick_cache.db

USER maverick

EXPOSE 8000

# /health answers 503 when the database cannot be reached. The image has no
# curl. A container started with another port or with --transport stdio needs
# its own check, or --no-healthcheck.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

# Start MCP server (streamable HTTP transport for container deployment)
CMD ["python", "-m", "maverick.server", "--transport", "http", "--host", "0.0.0.0", "--port", "8000"]
