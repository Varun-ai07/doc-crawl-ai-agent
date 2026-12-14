"""Chunking: overlap, the no-duplicate-tail rule, metadata."""

from __future__ import annotations

from itertools import pairwise

import pytest

from doc_crawl_agent.ingestion.chunking import chunk_documents, chunk_text
from doc_crawl_agent.models import CrawledPage


def test_empty_text_produces_no_chunks() -> None:
    assert chunk_text("") == []
    assert chunk_text("   \n\t ") == []


def test_short_text_is_one_chunk() -> None:
    assert chunk_text("hello world", chunk_size=100, overlap=10) == ["hello world"]


def test_chunks_overlap_by_the_configured_amount() -> None:
    text = "abcdefghij" * 5  # 50 chars
    chunks = chunk_text(text, chunk_size=20, overlap=5)
    assert chunks[0] == text[:20]
    assert chunks[1].startswith(text[15:20])


def test_no_duplicate_tail_chunk() -> None:
    """The old implementation emitted a final chunk made only of overlap text."""
    text = "".join(chr(ord("a") + index % 26) for index in range(100))
    chunks = chunk_text(text, chunk_size=30, overlap=10)
    assert len(chunks) == 5
    assert chunks[-1] == text[80:100]


def test_invalid_overlap_is_rejected() -> None:
    with pytest.raises(ValueError, match="smaller than chunk_size"):
        chunk_text("text", chunk_size=10, overlap=10)
    with pytest.raises(ValueError, match=">= 0"):
        chunk_text("text", chunk_size=10, overlap=-1)
    with pytest.raises(ValueError, match=">= 1"):
        chunk_text("text", chunk_size=0, overlap=0)


def test_chunk_documents_keeps_url_and_index() -> None:
    pages = [
        CrawledPage(url="https://a.test/one", text="y" * 250),
        CrawledPage(url="https://a.test/two", text="z" * 100),
    ]
    chunks = chunk_documents(pages, chunk_size=100, overlap=10)

    assert {chunk.url for chunk in chunks} == {"https://a.test/one", "https://a.test/two"}
    assert [chunk.chunk_id for chunk in chunks if chunk.url.endswith("two")] == [0]
    assert chunks[0].id == "https://a.test/one::chunk_0"


def test_chunk_ids_are_unique_per_page() -> None:
    chunks = chunk_documents([CrawledPage(url="https://a.test/one", text="q" * 500)], 100, 10)
    assert len({chunk.id for chunk in chunks}) == len(chunks)


def test_chunks_break_on_word_boundaries() -> None:
    text = "word " * 120  # every 5th character is a space, no sentence ends
    chunks = chunk_text(text, chunk_size=50, overlap=10)

    for chunk in chunks:
        # A window cut mid-token would leave a fragment like "wor" behind.
        assert set(chunk.split()) == {"word"}, chunk
        assert chunk == " ".join(chunk.split())


def test_chunks_prefer_sentence_ends() -> None:
    sentence = "This sentence has a handful of words in it. "
    text = sentence * 20
    chunks = chunk_text(text, chunk_size=120, overlap=20)

    # A window that starts on a sentence and contains a sentence end in its
    # second half is cut there rather than at an arbitrary space.
    assert chunks[0].endswith(".")
    for chunk in chunks:
        assert chunk.split()[-1][-1] in ".,;:!?"


def test_chunks_cover_the_whole_text() -> None:
    text = "alpha beta gamma delta epsilon zeta eta theta iota kappa " * 20
    chunks = chunk_text(text, chunk_size=80, overlap=15)

    assert chunks[0].startswith("alpha")
    assert chunks[-1].endswith("kappa")
    # Consecutive chunks must overlap or touch, never leave a gap.
    for previous, current in pairwise(chunks):
        assert current.split()[0] in previous.split()


def test_long_unbroken_text_still_chunks() -> None:
    chunks = chunk_text("x" * 300, chunk_size=100, overlap=10)

    assert len(chunks) == 4  # 100 + 90 + 90 + 30, with 10 characters of overlap
    assert all(len(chunk) <= 100 for chunk in chunks)
