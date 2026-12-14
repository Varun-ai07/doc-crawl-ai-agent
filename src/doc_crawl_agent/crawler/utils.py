"""URL helpers and small async utilities used by the crawler."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Iterable, Sequence
from urllib.parse import urlparse, urlunparse


def normalize_url(url: str) -> str:
    """Drop fragments, query strings and trailing slashes so one page counts once."""
    parsed = urlparse(url.strip())
    return urlunparse(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            parsed.path.rstrip("/"),
            "",
            "",
            "",
        )
    )


def is_http_url(url: str) -> bool:
    """True for absolute http(s) URLs."""
    parsed = urlparse(url)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def deduplicate_preserve_order(items: Iterable[str]) -> list[str]:
    """Remove duplicates without losing the original ordering."""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def chunk_list[T](items: Sequence[T], size: int) -> list[list[T]]:
    """Split a sequence into fixed-size batches (used for embedding requests)."""
    if size < 1:
        raise ValueError("size must be >= 1")
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


async def gather_with_limit[T](limit: int, awaitables: Iterable[Awaitable[T]]) -> list[T]:
    """Await every coroutine, running at most ``limit`` of them at a time."""
    if limit < 1:
        raise ValueError("limit must be >= 1")
    semaphore = asyncio.Semaphore(limit)

    async def run(awaitable: Awaitable[T]) -> T:
        async with semaphore:
            return await awaitable

    return list(await asyncio.gather(*(run(item) for item in awaitables)))
