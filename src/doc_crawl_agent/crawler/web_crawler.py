"""Breadth-first, bounded-concurrency crawler for documentation sites."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from urllib.parse import urljoin, urlparse

import aiohttp
from bs4 import BeautifulSoup
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt
from tenacity.wait import wait_exponential_jitter

from doc_crawl_agent.config import Settings
from doc_crawl_agent.crawler.utils import (
    deduplicate_preserve_order,
    gather_with_limit,
    is_http_url,
    normalize_url,
)
from doc_crawl_agent.models import CrawledPage

logger = logging.getLogger(__name__)

MIN_CONTENT_CHARS = 200

# A fetcher turns a URL into HTML. Tests inject a fake one, so no network is needed.
Fetcher = Callable[[str], Awaitable[str]]
LinkFilter = Callable[[str], bool]
ContentExtractor = Callable[[str, str], CrawledPage | None]


class FetchError(Exception):
    """Base class for fetch failures."""


class TransientFetchError(FetchError):
    """Retryable: timeouts, connection resets, 429 and 5xx."""


class PermanentFetchError(FetchError):
    """Not retryable: 4xx (other than 429), non-HTML bodies, oversized pages."""


async def fetch_page(
    session: aiohttp.ClientSession,
    url: str,
    *,
    timeout_s: float = 20.0,
    max_bytes: int = 5_000_000,
) -> str:
    """Fetch one page as HTML, or raise FetchError."""
    try:
        async with session.get(
            url,
            timeout=aiohttp.ClientTimeout(total=timeout_s),
            allow_redirects=True,
        ) as response:
            if response.status == 429 or response.status >= 500:
                raise TransientFetchError(f"HTTP {response.status} for {url}")
            if response.status >= 400:
                raise PermanentFetchError(f"HTTP {response.status} for {url}")

            content_type = response.headers.get("content-type", "")
            if "text/html" not in content_type:
                raise PermanentFetchError(
                    f"skipping non-HTML content-type {content_type!r} at {url}"
                )

            # StreamReader.read(n) can return early on a chunked, compressed body,
            # which silently truncates the page. iter_chunked reads to the end.
            chunks: list[bytes] = []
            total = 0
            async for chunk in response.content.iter_chunked(65536):
                total += len(chunk)
                if total > max_bytes:
                    raise PermanentFetchError(f"page larger than {max_bytes} bytes at {url}")
                chunks.append(chunk)
            return b"".join(chunks).decode(response.charset or "utf-8", errors="replace")
    except (TimeoutError, aiohttp.ClientError) as exc:
        raise TransientFetchError(f"{type(exc).__name__}: {exc} for {url}") from exc


def extract_links(html: str, base_url: str) -> list[str]:
    """Absolute http(s) links found on a page, in document order."""
    soup = BeautifulSoup(html, "html.parser")
    links: list[str] = []
    for tag in soup.find_all("a", href=True):
        href = tag["href"].strip()
        if not href or href.startswith("#") or href.startswith(("mailto:", "javascript:", "tel:")):
            continue
        absolute = urljoin(base_url, href)
        if is_http_url(absolute):
            links.append(absolute)
    return deduplicate_preserve_order(links)


def is_doc_url(url: str, allowed_host: str, path_prefix: str) -> bool:
    """True when a URL belongs to the documentation set being crawled."""
    parsed = urlparse(url)
    return parsed.netloc == allowed_host and parsed.path.startswith(path_prefix)


def extract_doc_content(html: str, url: str) -> CrawledPage | None:
    """Pull the readable text out of a documentation page's main content block."""
    soup = BeautifulSoup(html, "html.parser")
    main = soup.find("main") or soup.find("article")
    if main is None:
        logger.debug("no <main> or <article> element", extra={"url": url})
        return None

    text = main.get_text(separator=" ", strip=True)
    if len(text) < MIN_CONTENT_CHARS:
        logger.debug("content below the minimum length", extra={"url": url, "chars": len(text)})
        return None
    return CrawledPage(url=url, text=text)


def _retrying(fetcher: Fetcher, *, attempts: int, backoff_s: float) -> Fetcher:
    """Wrap a fetcher so transient failures are retried with exponential backoff."""
    initial = max(backoff_s, 0.01)

    async def wrapped(url: str) -> str:
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(attempts),
            wait=wait_exponential_jitter(multiplier=initial, max=initial * 8),
            retry=retry_if_exception_type(TransientFetchError),
            reraise=True,
        ):
            with attempt:
                return await fetcher(url)
        raise AssertionError("unreachable")

    return wrapped


async def _fetch_one(
    fetcher: Fetcher, url: str, *, delay_s: float, retries: int, backoff_s: float
) -> str | None:
    """Fetch a page, logging and swallowing failures so one bad URL can't stop a crawl."""
    if delay_s:
        await asyncio.sleep(delay_s)
    try:
        return await _retrying(fetcher, attempts=retries, backoff_s=backoff_s)(url)
    except PermanentFetchError as exc:
        logger.warning("skipping page", extra={"url": url, "reason": str(exc)})
    except TransientFetchError as exc:
        logger.warning("giving up after retries", extra={"url": url, "reason": str(exc)})
    except Exception as exc:
        logger.warning(
            "unexpected fetch failure",
            extra={"url": url, "reason": f"{type(exc).__name__}: {exc}"},
        )
    return None


async def crawl(
    start_url: str,
    max_pages: int,
    link_filter: LinkFilter,
    content_extractor: ContentExtractor,
    *,
    fetcher: Fetcher,
    concurrency: int = 8,
    delay_s: float = 0.0,
    retries: int = 3,
    backoff_s: float = 0.5,
) -> list[CrawledPage]:
    """Breadth-first crawl in waves, at most ``max_pages`` fetches and ``concurrency`` in flight."""
    start = normalize_url(start_url)
    visited: set[str] = {start}
    frontier: list[str] = [start]
    pages: list[CrawledPage] = []
    fetched = 0

    while frontier and fetched < max_pages:
        budget = max_pages - fetched
        wave = frontier[:budget]
        fetched += len(wave)
        logger.info("fetching wave", extra={"pages": len(wave), "fetched": fetched})

        html_by_url = await gather_with_limit(
            concurrency,
            (
                _fetch_one(
                    fetcher,
                    url,
                    delay_s=delay_s,
                    retries=retries,
                    backoff_s=backoff_s,
                )
                for url in wave
            ),
        )

        discovered: list[str] = []
        for url, html in zip(wave, html_by_url, strict=True):
            if html is None:
                continue
            try:
                page = content_extractor(html, url)
            except Exception as exc:
                logger.warning(
                    "content extraction failed",
                    extra={"url": url, "reason": f"{type(exc).__name__}: {exc}"},
                )
                page = None
            if page is not None:
                pages.append(page)

            for link in extract_links(html, url):
                if not link_filter(link):
                    continue
                candidate = normalize_url(link)
                if candidate in visited:
                    continue
                visited.add(candidate)
                discovered.append(candidate)

        frontier = discovered

    if fetched >= max_pages and frontier:
        logger.info("stopped at max_pages", extra={"max_pages": max_pages})
    logger.info(
        "crawl finished",
        extra={"fetched": fetched, "pages_kept": len(pages), "urls_seen": len(visited)},
    )
    return pages


async def crawl_docs(settings: Settings, fetcher: Fetcher | None = None) -> list[CrawledPage]:
    """Crawl the documentation site described by ``settings``."""
    link_filter = lambda url: is_doc_url(  # noqa: E731 - one-line predicate
        url, settings.allowed_host, settings.path_prefix
    )
    crawl_kwargs = {
        "start_url": settings.start_url,
        "max_pages": settings.max_pages,
        "link_filter": link_filter,
        "content_extractor": extract_doc_content,
        "concurrency": settings.max_concurrency,
        "delay_s": settings.request_delay_s,
        "retries": settings.max_retries,
        "backoff_s": settings.retry_backoff_s,
    }

    if fetcher is not None:
        return await crawl(fetcher=fetcher, **crawl_kwargs)  # type: ignore[arg-type]

    async with aiohttp.ClientSession(
        headers={"User-Agent": settings.user_agent, "Accept": "text/html,application/xhtml+xml"}
    ) as session:

        async def session_fetcher(url: str) -> str:
            return await fetch_page(
                session,
                url,
                timeout_s=settings.request_timeout_s,
                max_bytes=settings.max_page_bytes,
            )

        return await crawl(fetcher=session_fetcher, **crawl_kwargs)  # type: ignore[arg-type]
