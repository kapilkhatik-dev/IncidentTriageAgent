FROM python:3.11-slim

WORKDIR /app
ENV PYTHONPATH=/app

# Install uv for fast dependency resolution
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# The editable package needs src/ available at install time.
COPY pyproject.toml uv.lock ./
COPY src/ ./src/
RUN uv pip install --system -e ".[all,demo]"

# Copy sample data
COPY data/runbooks/ ./data/runbooks/
COPY data/team-directory.md ./data/
COPY data/test-cases.yaml ./data/

# ChromaDB is populated at runtime via the ingestion step (see docker-compose.yml).
# The data/chroma_db directory is mounted as a volume so it persists across restarts.

EXPOSE 8000 8501
