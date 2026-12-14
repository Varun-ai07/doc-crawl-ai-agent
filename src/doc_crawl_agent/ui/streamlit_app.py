"""Streamlit UI: ask questions over the locally indexed documentation."""

from __future__ import annotations

import asyncio

import streamlit as st

from doc_crawl_agent.agent.doc_agent import answer_question
from doc_crawl_agent.config import Settings
from doc_crawl_agent.ingestion.embeddings import OllamaUnavailableError
from doc_crawl_agent.pipeline import make_chat, make_embedder, open_store


@st.cache_resource
def load_resources() -> tuple[Settings, object, object, object]:
    """Load settings, store, embedder and chat model once per Streamlit process."""
    settings = Settings()
    return (
        settings,
        open_store(settings),
        make_embedder(settings),
        make_chat(settings),
    )


def main() -> None:
    st.set_page_config(page_title="Documentation AI Assistant", layout="wide")
    st.title("📚 Documentation AI Assistant")
    st.write(
        "Ask questions over crawled technical documentation. "
        "Answers use only the retrieved documentation context."
    )

    try:
        settings, store, embedder, chat = load_resources()
    except Exception as exc:
        st.error(f"Could not open the vector store: {exc}")
        st.stop()
        return

    with st.sidebar:
        st.subheader("Index")
        st.metric("Chunks", store.count)
        st.caption(f"Store: `{settings.persist_dir}` / `{settings.collection_name}`")
        st.caption(f"Embeddings: `{settings.embedding_model}`")
        st.caption(f"Chat: `{settings.chat_model}`")

    if store.count == 0:
        st.info("The index is empty. Build it first:\n\n```\npython -m doc_crawl_agent build\n```")
        return

    query = st.text_input(
        "Enter your question:",
        placeholder="e.g. How does Pydantic AI handle tools?",
    )
    if not query:
        return

    try:
        with st.spinner("Searching documentation..."):
            query_vector = asyncio.run(embedder.embed_one(query))
            docs = store.search(query_vector, k=settings.top_k)
    except OllamaUnavailableError as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f"Embedding the question failed: {exc}")
        return

    if not docs:
        st.warning("No relevant documentation found.")
        return

    with st.spinner("Generating answer..."):
        try:
            answer = asyncio.run(answer_question(query, docs, chat))
        except Exception as exc:
            st.error(f"Generating the answer failed: {exc}")
            return

    st.subheader("Answer")
    st.write(answer.text)

    with st.expander("Sources"):
        for number, doc in enumerate(docs, start=1):
            score = "" if doc.distance is None else f"  (distance {doc.distance:.4f})"
            st.markdown(f"**Source {number}**{score}  \n{doc.url}")
            st.caption(doc.text[:400] + ("..." if len(doc.text) > 400 else ""))


main()
