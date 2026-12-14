"""Character-based chunking with overlap, keeping each chunk tied to its page URL."""

from __future__ import annotations

import logging
from collections.abc import Iterable

from doc_crawl_agent.models import CrawledPage, TextChunk

logger = logging.getLogger(__name__)


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into overlapping windows that break on sentence, line or word edges.

    Windows are measured in characters, but a window is pulled back to the nearest
    sentence end, newline or space so a chunk does not begin or end mid-word. The
    tail is only emitted once: if what is left after a window is no longer than the
    overlap, it is already covered and produces no extra chunk.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    if not text or not text.strip():
        return []

    chunks: list[str] = []
    start = 0
    length = len(text)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            window = text[start:end]
            # Prefer a sentence end, then a line break, then any space. Never
            # shrink a window below half its size just to find a boundary.
            for separator in (". ", "! ", "? ", "\n", " "):
                cut = window.rfind(separator)
                if cut >= chunk_size // 2:
                    end = start + cut + 1
                    break

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= length:
            break

        next_start = end - overlap
        if next_start <= start:
            next_start = start + 1
        space = text.find(" ", next_start, next_start + overlap + 1)
        if space != -1:
            next_start = space + 1
        if length - next_start <= overlap:
            break
        start = next_start

    return chunks


def chunk_documents(
    documents: Iterable[CrawledPage],
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[TextChunk]:
    """Chunk crawled pages into citeable pieces."""
    all_chunks: list[TextChunk] = []
    pages = 0
    for document in documents:
        pages += 1
        pieces = chunk_text(document.text, chunk_size=chunk_size, overlap=overlap)
        for index, piece in enumerate(pieces):
            all_chunks.append(TextChunk(url=document.url, chunk_id=index, text=piece))
    logger.info("chunked documents", extra={"documents": pages, "chunks": len(all_chunks)})
    return all_chunks
