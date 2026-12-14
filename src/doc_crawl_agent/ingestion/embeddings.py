"""Embedding backends: Ollama for real use, a deterministic hash embedder for offline runs."""

from __future__ import annotations

import hashlib
import logging
import math
import re
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from ollama import AsyncClient, ResponseError
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt
from tenacity.wait import wait_exponential_jitter

from doc_crawl_agent.crawler.utils import chunk_list
from doc_crawl_agent.models import EmbeddedChunk, TextChunk

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class OllamaUnavailableError(RuntimeError):
    """Ollama is not reachable, or a required model is missing."""


class OllamaModelMissingError(OllamaUnavailableError):
    """Ollama answered, but one of the required models is not pulled."""

    def __init__(self, host: str, missing: Sequence[str]) -> None:
        self.host = host
        self.missing = list(missing)
        super().__init__(
            f"Ollama is running at {host} but these models are not pulled: "
            + ", ".join(self.missing)
            + ". Run: "
            + "; ".join(f"ollama pull {model}" for model in self.missing)
        )


@runtime_checkable
class Embedder(Protocol):
    """Anything that turns text into vectors."""

    name: str

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of texts."""
        ...

    async def embed_one(self, text: str) -> list[float]:
        """Embed a single text."""
        ...


class HashingEmbedder:
    """Deterministic offline embedder: hashed bag of words, L2-normalised.

    It exists so the pipeline, the tests and a key-less demo can run without a
    model server. It is not a semantic model and is not a replacement for one.
    """

    name = "hashing"

    def __init__(self, dim: int = 256) -> None:
        if dim < 8:
            raise ValueError("dim must be >= 8")
        self.dim = dim

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in _TOKEN_RE.findall(text.lower()):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self.dim
            vector[index] += 1.0 if digest[4] & 1 else -1.0
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            vector[0] = 1.0
            return vector
        return [value / norm for value in vector]

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    async def embed_one(self, text: str) -> list[float]:
        return self._vector(text)


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    return isinstance(exc, ResponseError) and getattr(exc, "status_code", 0) >= 500


class OllamaEmbedder:
    """Embeddings from a local Ollama server (default model: nomic-embed-text)."""

    def __init__(
        self,
        model: str = "nomic-embed-text",
        host: str = "http://localhost:11434",
        batch_size: int = 16,
        max_retries: int = 3,
        backoff_s: float = 0.5,
        client: AsyncClient | None = None,
    ) -> None:
        self.model = model
        self.name = f"ollama:{model}"
        self.batch_size = max(1, batch_size)
        self.max_retries = max(1, max_retries)
        self.backoff_s = max(backoff_s, 0.01)
        self._client = client or AsyncClient(host=host)

    async def _embed_batch(self, batch: Sequence[str]) -> list[list[float]]:
        initial = self.backoff_s
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(self.max_retries),
            wait=wait_exponential_jitter(multiplier=initial, max=initial * 8),
            retry=retry_if_exception(_is_retryable),
            reraise=True,
        ):
            with attempt:
                response = await self._client.embed(model=self.model, input=list(batch))
                return [list(vector) for vector in response.embeddings]
        raise AssertionError("unreachable")

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for batch in chunk_list(list(texts), self.batch_size):
            vectors.extend(await self._embed_batch(batch))
        return vectors

    async def embed_one(self, text: str) -> list[float]:
        vectors = await self.embed([text])
        return vectors[0]


async def embed_chunks(
    chunks: Sequence[TextChunk],
    embedder: Embedder,
    batch_size: int = 16,
) -> list[EmbeddedChunk]:
    """Embed every chunk, in batches, logging progress as it goes."""
    if not chunks:
        return []

    embedded: list[EmbeddedChunk] = []
    batches = chunk_list(list(chunks), max(1, batch_size))
    for number, batch in enumerate(batches, start=1):
        vectors = await embedder.embed([chunk.text for chunk in batch])
        if len(vectors) != len(batch):
            raise RuntimeError(
                f"embedder {embedder.name} returned {len(vectors)} vectors for {len(batch)} texts"
            )
        embedded.extend(
            EmbeddedChunk(url=chunk.url, chunk_id=chunk.chunk_id, text=chunk.text, embedding=vector)
            for chunk, vector in zip(batch, vectors, strict=True)
        )
        if number == len(batches) or number % 10 == 0:
            logger.info(
                "embedding progress",
                extra={
                    "batch": number,
                    "of": len(batches),
                    "chunks_done": len(embedded),
                    "chunks_total": len(chunks),
                },
            )
        else:
            logger.debug(
                "embedded batch",
                extra={"batch": number, "of": len(batches), "chunks_done": len(embedded)},
            )
    logger.info(
        "embeddings ready",
        extra={"chunks": len(embedded), "batches": len(batches), "embedder": embedder.name},
    )
    return embedded


async def check_ollama(
    host: str = "http://localhost:11434",
    required_models: Sequence[str] = (),
    client: AsyncClient | None = None,
) -> list[str]:
    """Fail fast with an actionable message when Ollama or a model is missing."""
    ollama = client or AsyncClient(host=host)
    try:
        listing = await ollama.list()
    except Exception as exc:
        raise OllamaUnavailableError(
            f"cannot reach Ollama at {host} ({type(exc).__name__}). "
            "Install it from https://ollama.com/download, start it, then run: "
            + "; ".join(f"ollama pull {model}" for model in required_models)
        ) from exc

    installed = [
        getattr(model, "model", None) or getattr(model, "name", "") for model in listing.models
    ]
    installed = [name for name in installed if name]
    missing = [
        model
        for model in required_models
        if not any(name == model or name.split(":")[0] == model.split(":")[0] for name in installed)
    ]
    if missing:
        raise OllamaModelMissingError(host, missing)
    return installed
