FROM python:3.11-slim-bookworm

WORKDIR /app
ENV PYTHONPATH=/app

# Pin the dependency manager; install only the provider extras in use.
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv
ARG PROVIDER_EXTRAS="--extra openai"

# The editable package needs src/ available at install time.
COPY pyproject.toml uv.lock ./
COPY src/ ./src/
RUN uv sync --locked --no-dev --no-editable ${PROVIDER_EXTRAS}
ENV PATH="/app/.venv/bin:${PATH}"

# Copy sample data
COPY data/runbooks/ ./data/runbooks/
COPY data/team-directory.md ./data/
COPY data/test-cases.yaml ./data/

# ChromaDB is populated at runtime via the ingestion step (see docker-compose.yml).
# The data/chroma_db directory is mounted as a volume so it persists across restarts.

RUN useradd --create-home --uid 10001 appuser && \
    mkdir -p /app/data/chroma_db && chown -R appuser:appuser /app/data
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"
