"""Embedding backends and batching."""

from __future__ import annotations

import math

import pytest

from doc_crawl_agent.ingestion.embeddings import (
    HashingEmbedder,
    OllamaEmbedder,
    embed_chunks,
)
from doc_crawl_agent.models import TextChunk


async def test_hashing_embedder_is_deterministic() -> None:
    embedder = HashingEmbedder(dim=64)
    first = await embedder.embed(["retrieval augmented generation"])
    second = await embedder.embed(["retrieval augmented generation"])
    assert first == second
    assert len(first[0]) == 64


async def test_hashing_embedder_vectors_are_unit_length() -> None:
    vector = await HashingEmbedder(dim=32).embed_one("tools, agents, and models")
    assert math.isclose(math.sqrt(sum(value * value for value in vector)), 1.0, rel_tol=1e-9)


async def test_hashing_embedder_separates_different_text() -> None:
    embedder = HashingEmbedder(dim=256)
    a, b = await embedder.embed(["agent tools", "unrelated cooking recipe"])
    similarity = sum(x * y for x, y in zip(a, b, strict=True))
    assert similarity < 0.2


async def test_hashing_embedder_handles_empty_text() -> None:
    vector = await HashingEmbedder(dim=8).embed_one("")
    assert len(vector) == 8
    assert any(value != 0.0 for value in vector)


def test_hashing_embedder_rejects_tiny_dimension() -> None:
    with pytest.raises(ValueError, match="dim"):
        HashingEmbedder(dim=4)


class RecordingEmbedder:
    """Records the size of every batch it is asked to embed."""

    name = "recording"

    def __init__(self) -> None:
        self.batches: list[int] = []

    async def embed(self, texts):
        self.batches.append(len(texts))
        return [[float(len(text))] for text in texts]

    async def embed_one(self, text):
        return [float(len(text))]


async def test_embed_chunks_splits_into_batches_and_keeps_metadata() -> None:
    chunks = [
        TextChunk(url="https://a.test/x", chunk_id=index, text="t" * (index + 1))
        for index in range(5)
    ]
    embedder = RecordingEmbedder()

    embedded = await embed_chunks(chunks, embedder, batch_size=2)

    assert embedder.batches == [2, 2, 1]
    assert [chunk.chunk_id for chunk in embedded] == [0, 1, 2, 3, 4]
    assert embedded[0].id == "https://a.test/x::chunk_0"
    assert embedded[4].embedding == [5.0]


async def test_embed_chunks_of_nothing_is_a_no_op() -> None:
    embedder = RecordingEmbedder()
    assert await embed_chunks([], embedder, batch_size=2) == []
    assert embedder.batches == []


class ShortEmbedder(RecordingEmbedder):
    async def embed(self, texts):
        return [[0.0] for _ in texts][:-1]


async def test_embed_chunks_detects_a_short_response() -> None:
    chunks = [TextChunk(url="u", chunk_id=0, text="a"), TextChunk(url="u", chunk_id=1, text="b")]
    with pytest.raises(RuntimeError, match="returned 1 vectors"):
        await embed_chunks(chunks, ShortEmbedder(), batch_size=2)


def test_ollama_embedder_name_includes_the_model() -> None:
    embedder = OllamaEmbedder(model="nomic-embed-text", client=object())  # type: ignore[arg-type]
    assert embedder.name == "ollama:nomic-embed-text"
