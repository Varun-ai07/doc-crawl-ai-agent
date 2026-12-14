"""The whole pipeline, end to end, with a fake site and the offline embedder."""

from __future__ import annotations

import pytest

from doc_crawl_agent.agent.doc_agent import NO_ANSWER, ExtractiveChat
from doc_crawl_agent.ingestion.embeddings import HashingEmbedder
from doc_crawl_agent.models import RetrievedChunk
from doc_crawl_agent.pipeline import above_relevance, ask, build_index, diversify, open_store
from tests.conftest import FakeFetcher, make_page

BASE = "https://docs.example.test"


@pytest.fixture
def site() -> FakeFetcher:
    return FakeFetcher(
        {
            f"{BASE}/docs/ai/start": make_page(
                "Overview",
                body="Tools are functions the model can call.",
                links=[f"{BASE}/docs/ai/tools/"],
            ),
            f"{BASE}/docs/ai/tools": make_page(
                "Tools",
                body="Register a tool with the agent using the tool decorator.",
            ),
        }
    )


async def test_build_then_query(settings, site: FakeFetcher) -> None:
    result = await build_index(
        settings, fetcher=site, embedder=HashingEmbedder(dim=512), reset=True
    )

    assert result.pages == 2
    assert result.chunks == result.stored > 0
    assert open_store(settings).count == result.chunks

    answer = await ask(
        "How do I register a tool?",
        settings,
        embedder=HashingEmbedder(dim=512),
        chat=ExtractiveChat(),
    )

    assert answer.text
    assert answer.sources
    assert all(source.url.startswith(BASE) for source in answer.sources)


async def test_rebuild_replaces_instead_of_duplicating(settings, site: FakeFetcher) -> None:
    first = await build_index(settings, fetcher=site, embedder=HashingEmbedder(128), reset=True)
    second = await build_index(settings, fetcher=site, embedder=HashingEmbedder(128), reset=True)

    assert first.stored == second.stored
    assert open_store(settings).count == second.stored


async def test_query_against_empty_index_says_it_cannot_answer(settings) -> None:
    answer = await ask(
        "What is a tool?",
        settings,
        embedder=HashingEmbedder(64),
        chat=ExtractiveChat(),
    )

    assert answer.text == NO_ANSWER
    assert answer.sources == []


async def test_empty_crawl_indexes_nothing(settings) -> None:
    empty_site = FakeFetcher({}, permanent_failures={settings.start_url.rstrip("/")})

    result = await build_index(
        settings, fetcher=empty_site, embedder=HashingEmbedder(64), reset=True
    )

    assert result.pages == 0
    assert result.chunks == 0
    assert open_store(settings).count == 0


def _chunk(url: str, chunk_id: int, distance: float) -> RetrievedChunk:
    return RetrievedChunk(url=url, chunk_id=chunk_id, text="text", distance=distance)


def test_diversify_caps_chunks_per_page() -> None:
    found = [
        _chunk("https://a.test/one", 0, 0.10),
        _chunk("https://a.test/one", 1, 0.11),
        _chunk("https://a.test/one", 2, 0.12),
        _chunk("https://a.test/two", 0, 0.20),
    ]

    kept = diversify(found, max_per_source=2)

    assert [chunk.chunk_id for chunk in kept] == [0, 1, 0]
    assert kept[-1].url == "https://a.test/two"


def test_relevance_gate_drops_distant_chunks() -> None:
    found = [_chunk("https://a.test/one", 0, 0.20), _chunk("https://a.test/two", 0, 0.80)]

    assert above_relevance(found, max_distance=0.0) == found  # 0 disables the gate
    assert [chunk.distance for chunk in above_relevance(found, max_distance=0.5)] == [0.2]


async def test_ask_refuses_when_nothing_is_close_enough(settings, site: FakeFetcher) -> None:
    await build_index(settings, fetcher=site, embedder=HashingEmbedder(128), reset=True)
    strict = settings.model_copy(update={"max_distance": 0.0001})

    answer = await ask(
        "How do I register a tool?",
        strict,
        embedder=HashingEmbedder(128),
        chat=ExtractiveChat(),
    )

    assert answer.text == NO_ANSWER
    assert answer.sources == []
