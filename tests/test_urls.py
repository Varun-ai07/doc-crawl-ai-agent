"""URL normalisation and small helpers."""

from __future__ import annotations

import pytest

from doc_crawl_agent.crawler.utils import (
    chunk_list,
    deduplicate_preserve_order,
    gather_with_limit,
    is_http_url,
    normalize_url,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "https://Docs.Pydantic.dev/docs/ai/overview/",
            "https://docs.pydantic.dev/docs/ai/overview",
        ),
        (
            "https://docs.pydantic.dev/docs/ai/overview#tools",
            "https://docs.pydantic.dev/docs/ai/overview",
        ),
        (
            "https://docs.pydantic.dev/docs/ai/overview?x=1",
            "https://docs.pydantic.dev/docs/ai/overview",
        ),
        ("  https://a.test/b/  ", "https://a.test/b"),
    ],
)
def test_normalize_url(raw: str, expected: str) -> None:
    assert normalize_url(raw) == expected


def test_normalize_url_collapses_variants_of_the_same_page() -> None:
    variants = {
        "https://a.test/docs/ai/x/",
        "https://a.test/docs/ai/x",
        "https://a.test/docs/ai/x#section",
        "https://a.test/docs/ai/x?utm_source=nav",
    }
    assert len({normalize_url(url) for url in variants}) == 1


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://a.test/x", True),
        ("http://a.test/x", True),
        ("ftp://a.test/x", False),
        ("/docs/ai/x", False),
        ("mailto:someone@a.test", False),
    ],
)
def test_is_http_url(url: str, expected: bool) -> None:
    assert is_http_url(url) is expected


def test_deduplicate_preserve_order() -> None:
    assert deduplicate_preserve_order(["b", "a", "b", "c", "a"]) == ["b", "a", "c"]


def test_chunk_list_splits_evenly_and_keeps_remainder() -> None:
    assert chunk_list([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
    assert chunk_list([], 3) == []


def test_chunk_list_rejects_zero_size() -> None:
    with pytest.raises(ValueError, match="size"):
        chunk_list([1], 0)


async def test_gather_with_limit_runs_everything() -> None:
    async def double(value: int) -> int:
        return value * 2

    assert await gather_with_limit(2, [double(1), double(2), double(3)]) == [2, 4, 6]


async def test_gather_with_limit_rejects_zero() -> None:
    with pytest.raises(ValueError, match="limit"):
        await gather_with_limit(0, [])
