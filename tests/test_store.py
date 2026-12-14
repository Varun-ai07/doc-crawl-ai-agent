"""Vector store: upsert, search, reset."""

from __future__ import annotations

from doc_crawl_agent.models import EmbeddedChunk
from doc_crawl_agent.vectorstore.chroma_store import ChromaStore


def _chunk(url: str, chunk_id: int, text: str, vector: list[float]) -> EmbeddedChunk:
    return EmbeddedChunk(url=url, chunk_id=chunk_id, text=text, embedding=vector)


def test_upsert_then_count(tmp_path) -> None:
    store = ChromaStore(persist_dir=tmp_path / "chroma", collection_name="test-collection")
    assert store.count == 0

    store.upsert([_chunk("https://a.test/x", 0, "hello", [1.0, 0.0])])

    assert store.count == 1


def test_upsert_is_idempotent(tmp_path) -> None:
    store = ChromaStore(persist_dir=tmp_path / "chroma", collection_name="test-collection")
    chunk = _chunk("https://a.test/x", 0, "hello", [1.0, 0.0])

    store.upsert([chunk])
    store.upsert([chunk])

    assert store.count == 1


def test_search_returns_nearest_first_with_metadata(tmp_path) -> None:
    store = ChromaStore(persist_dir=tmp_path / "chroma", collection_name="test-collection")
    store.upsert(
        [
            _chunk("https://a.test/tools", 0, "tools are functions", [1.0, 0.0]),
            _chunk("https://a.test/agents", 0, "agents call tools", [0.0, 1.0]),
        ]
    )

    results = store.search([1.0, 0.05], k=2)

    assert [result.url for result in results] == ["https://a.test/tools", "https://a.test/agents"]
    assert results[0].text == "tools are functions"
    assert results[0].distance is not None and results[0].distance < 0.01


def test_search_on_empty_store_returns_nothing(tmp_path) -> None:
    store = ChromaStore(persist_dir=tmp_path / "chroma", collection_name="test-collection")
    assert store.search([1.0, 0.0], k=3) == []


def test_search_k_is_capped_at_collection_size(tmp_path) -> None:
    store = ChromaStore(persist_dir=tmp_path / "chroma", collection_name="test-collection")
    store.upsert([_chunk("https://a.test/x", 0, "only one", [1.0, 0.0])])

    assert len(store.search([1.0, 0.0], k=10)) == 1


def test_reset_clears_the_collection(tmp_path) -> None:
    store = ChromaStore(persist_dir=tmp_path / "chroma", collection_name="test-collection")
    store.upsert([_chunk("https://a.test/x", 0, "hello", [1.0, 0.0])])

    store.reset()

    assert store.count == 0


def test_store_persists_across_instances(tmp_path) -> None:
    first = ChromaStore(persist_dir=tmp_path / "chroma", collection_name="test-collection")
    first.upsert([_chunk("https://a.test/x", 0, "hello", [1.0, 0.0])])

    second = ChromaStore(persist_dir=tmp_path / "chroma", collection_name="test-collection")

    assert second.count == 1
    assert second.search([1.0, 0.0], k=1)[0].text == "hello"
