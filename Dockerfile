# syntax=docker/dockerfile:1
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DOC_CRAWL_PERSIST_DIR=/app/data/chroma

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

RUN useradd --create-home --uid 10001 app \
    && mkdir -p /app/data \
    && chown -R app:app /app
USER app

# Ollama is expected to run outside the container:
#   docker run --rm -e DOC_CRAWL_OLLAMA_HOST=http://host.docker.internal:11434 doc-crawl-agent
ENTRYPOINT ["python", "-m", "doc_crawl_agent"]
CMD ["build"]
