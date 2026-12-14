"""Chunking and embedding."""

from doc_crawl_agent.ingestion.chunking import chunk_documents, chunk_text
from doc_crawl_agent.ingestion.embeddings import (
    Embedder,
    HashingEmbedder,
    OllamaEmbedder,
    OllamaUnavailableError,
    check_ollama,
    embed_chunks,
)

__all__ = [
    "Embedder",
    "HashingEmbedder",
    "OllamaEmbedder",
    "OllamaUnavailableError",
    "check_ollama",
    "chunk_documents",
    "chunk_text",
    "embed_chunks",
]
