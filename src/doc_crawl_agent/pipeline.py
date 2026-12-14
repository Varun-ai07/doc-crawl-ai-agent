"""The pipeline: crawl -> chunk -> embed -> store, and retrieve -> answer."""

from __future__ import annotations

import logging

from doc_crawl_agent.agent.doc_agent import NO_ANSWER, ChatModel, OllamaChat, answer_question
from doc_crawl_agent.config import Settings
from doc_crawl_agent.crawler.web_crawler import Fetcher, crawl_docs
from doc_crawl_agent.ingestion.chunking import chunk_documents
from doc_crawl_agent.ingestion.embeddings import (
    Embedder,
    HashingEmbedder,
    OllamaEmbedder,
    embed_chunks,
)
from doc_crawl_agent.models import Answer, BuildResult, RetrievedChunk
from doc_crawl_agent.vectorstore.chroma_store import ChromaStore

logger = logging.getLogger(__name__)


def make_embedder(settings: Settings, kind: str = "ollama") -> Embedder:
    """Build the embedder named on the command line."""
    if kind == "hashing":
        return HashingEmbedder()
    return OllamaEmbedder(
        model=settings.embedding_model,
        host=settings.ollama_host,
        batch_size=settings.embed_batch_size,
        max_retries=settings.max_retries,
        backoff_s=settings.retry_backoff_s,
    )


def make_chat(settings: Settings, kind: str = "ollama") -> ChatModel:
    """Build the chat model named on the command line."""
    if kind == "stub":
        from doc_crawl_agent.agent.doc_agent import ExtractiveChat

        return ExtractiveChat()
    return OllamaChat(
        model=settings.chat_model,
        host=settings.ollama_host,
        temperature=settings.temperature,
        max_retries=settings.max_retries,
        backoff_s=settings.retry_backoff_s,
    )


def open_store(settings: Settings, *, reset: bool = False) -> ChromaStore:
    """Open (and optionally clear) the local vector store."""
    store = ChromaStore(persist_dir=settings.persist_dir, collection_name=settings.collection_name)
    if reset:
        store.reset()
    return store


async def build_index(
    settings: Settings,
    *,
    fetcher: Fetcher | None = None,
    embedder: Embedder | None = None,
    reset: bool = False,
) -> BuildResult:
    """Run the full ingestion pipeline and persist the vectors."""
    embedder = embedder or make_embedder(settings)
    store = open_store(settings, reset=reset)

    logger.info(
        "starting crawl",
        extra={
            "start_url": settings.start_url,
            "max_pages": settings.max_pages,
            "concurrency": settings.max_concurrency,
        },
    )
    pages = await crawl_docs(settings, fetcher=fetcher)
    if not pages:
        logger.warning("crawl returned no pages; nothing was indexed")

    chunks = chunk_documents(pages, chunk_size=settings.chunk_size, overlap=settings.chunk_overlap)
    embedded = await embed_chunks(chunks, embedder, batch_size=settings.embed_batch_size)
    stored = store.upsert(embedded)

    result = BuildResult(
        pages=len(pages),
        chunks=len(chunks),
        stored=stored,
        persist_dir=str(settings.persist_dir),
        collection=settings.collection_name,
    )
    logger.info("index built", extra=result.model_dump())
    return result


def diversify(chunks: list[RetrievedChunk], max_per_source: int) -> list[RetrievedChunk]:
    """Keep the best chunks, but at most ``max_per_source`` from any one page.

    Five overlapping windows from one page crowd out the page that actually
    answers the question, which matters most for small local models.
    """
    kept: list[RetrievedChunk] = []
    seen: dict[str, int] = {}
    for chunk in chunks:
        used = seen.get(chunk.url, 0)
        if used >= max_per_source:
            continue
        seen[chunk.url] = used + 1
        kept.append(chunk)
    return kept


def above_relevance(chunks: list[RetrievedChunk], max_distance: float) -> list[RetrievedChunk]:
    """Drop chunks that are not close enough to the question. 0 disables the gate."""
    if max_distance <= 0:
        return chunks
    return [chunk for chunk in chunks if chunk.distance is None or chunk.distance <= max_distance]


async def ask(
    question: str,
    settings: Settings,
    *,
    embedder: Embedder | None = None,
    chat: ChatModel | None = None,
    k: int | None = None,
    store: ChromaStore | None = None,
) -> Answer:
    """Retrieve the closest chunks and answer from them."""
    embedder = embedder or make_embedder(settings)
    chat = chat or make_chat(settings)
    store = store or open_store(settings)

    if store.count == 0:
        logger.warning("vector store is empty", extra={"persist_dir": str(settings.persist_dir)})

    query_vector = await embedder.embed_one(question)
    found = store.search(query_vector, k=k or settings.top_k)
    retrieved = above_relevance(
        diversify(found, settings.max_chunks_per_source), settings.max_distance
    )
    logger.info(
        "retrieved chunks",
        extra={
            "question": question,
            "found": len(found),
            "used": len(retrieved),
            "best_distance": (
                round(found[0].distance, 4) if found and found[0].distance is not None else None
            ),
        },
    )
    if not retrieved:
        logger.warning(
            "no chunk passed the relevance gate, refusing to answer",
            extra={"max_distance": settings.max_distance},
        )
        return Answer(text=NO_ANSWER, sources=[])
    return await answer_question(question, retrieved, chat, min_grounding=settings.min_grounding)
