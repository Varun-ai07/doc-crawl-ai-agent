"""The Streamlit app, rendered headlessly. No browser, no model server."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from doc_crawl_agent.ingestion.embeddings import HashingEmbedder
from doc_crawl_agent.models import EmbeddedChunk
from doc_crawl_agent.vectorstore.chroma_store import ChromaStore

UI_SCRIPT = (
    Path(__file__).resolve().parents[1] / "src" / "doc_crawl_agent" / "ui" / "streamlit_app.py"
)


@pytest.fixture(autouse=True)
def clear_streamlit_cache():
    """@st.cache_resource is process-wide, so each test starts from a cold cache."""
    import streamlit as st

    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


def _use(settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOC_CRAWL_PERSIST_DIR", str(settings.persist_dir))
    monkeypatch.setenv("DOC_CRAWL_COLLECTION_NAME", settings.collection_name)


def _seed(settings) -> None:
    vector = asyncio.run(HashingEmbedder(dim=32).embed_one("tools are functions"))
    store = ChromaStore(settings.persist_dir, settings.collection_name)
    store.upsert(
        [
            EmbeddedChunk(
                url="https://a.test/tools",
                chunk_id=0,
                text="Tools are functions the model can call.",
                embedding=vector,
            )
        ]
    )


def test_empty_index_tells_the_user_how_to_build_it(settings, monkeypatch) -> None:
    _use(settings, monkeypatch)

    app = AppTest.from_file(str(UI_SCRIPT), default_timeout=30)
    app.run()

    assert not app.exception
    assert "Documentation AI Assistant" in app.title[0].value
    assert any("The index is empty" in block.value for block in app.info)


def test_built_index_offers_the_question_box(settings, monkeypatch) -> None:
    _seed(settings)
    _use(settings, monkeypatch)

    app = AppTest.from_file(str(UI_SCRIPT), default_timeout=30)
    app.run()

    assert not app.exception
    assert app.text_input[0].label == "Enter your question:"
    assert str(app.metric[0].value) == "1"


def test_question_without_a_model_server_shows_an_error_not_a_traceback(
    settings, monkeypatch
) -> None:
    _seed(settings)
    _use(settings, monkeypatch)

    app = AppTest.from_file(str(UI_SCRIPT), default_timeout=60)
    app.run()
    app.text_input[0].set_value("What is a tool?").run()

    assert not app.exception
    assert any("failed" in block.value.lower() for block in app.error)
