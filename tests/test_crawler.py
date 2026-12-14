"""Crawler behaviour, driven by a fake fetcher: no network, no server."""

from __future__ import annotations

import logging

import pytest

from doc_crawl_agent.crawler.web_crawler import (
    PermanentFetchError,
    TransientFetchError,
    crawl,
    crawl_docs,
    extract_doc_content,
    extract_links,
    is_doc_url,
)
from doc_crawl_agent.models import CrawledPage
from tests.conftest import FakeFetcher, make_page

BASE = "https://docs.example.test"


def _crawl(fetcher, max_pages: int = 10, concurrency: int = 2):
    return crawl(
        start_url=f"{BASE}/docs/ai/start/",
        max_pages=max_pages,
        link_filter=lambda url: is_doc_url(url, "docs.example.test", "/docs/ai/"),
        content_extractor=extract_doc_content,
        fetcher=fetcher,
        concurrency=concurrency,
        retries=3,
        backoff_s=0.01,
    )


async def test_crawl_follows_in_scope_links_and_keeps_main_content() -> None:
    fetcher = FakeFetcher(
        {
            f"{BASE}/docs/ai/start": make_page("Start", links=[f"{BASE}/docs/ai/tools/"]),
            f"{BASE}/docs/ai/tools": make_page("Tools", links=[f"{BASE}/docs/ai/agents/"]),
            f"{BASE}/docs/ai/agents": make_page("Agents"),
        }
    )

    pages = await _crawl(fetcher)

    assert [page.url for page in pages] == [
        f"{BASE}/docs/ai/start",
        f"{BASE}/docs/ai/tools",
        f"{BASE}/docs/ai/agents",
    ]
    assert all(isinstance(page, CrawledPage) for page in pages)
    assert "nav" not in pages[0].text  # only the <main> block is kept


async def test_crawl_ignores_off_site_and_out_of_scope_links() -> None:
    fetcher = FakeFetcher(
        {
            f"{BASE}/docs/ai/start": make_page(
                "Start",
                links=[
                    "https://github.com/pydantic/pydantic-ai",
                    f"{BASE}/blog/post/",
                    f"{BASE}/docs/ai/tools/",
                ],
            ),
            f"{BASE}/docs/ai/tools": make_page("Tools"),
        }
    )

    pages = await _crawl(fetcher)

    assert [page.url for page in pages] == [f"{BASE}/docs/ai/start", f"{BASE}/docs/ai/tools"]
    assert all("github.com" not in url and "/blog/" not in url for url in fetcher.calls)


async def test_crawl_visits_each_page_once_across_url_variants() -> None:
    fetcher = FakeFetcher(
        {
            f"{BASE}/docs/ai/start": make_page(
                "Start",
                links=[
                    f"{BASE}/docs/ai/tools/",
                    f"{BASE}/docs/ai/tools#section",
                    f"{BASE}/docs/ai/tools?utm=x",
                ],
            ),
            f"{BASE}/docs/ai/tools": make_page("Tools"),
        }
    )

    await _crawl(fetcher)

    assert fetcher.calls.count(f"{BASE}/docs/ai/tools") == 1


async def test_crawl_stops_at_max_pages() -> None:
    links = [f"{BASE}/docs/ai/page{index}/" for index in range(10)]
    pages = {f"{BASE}/docs/ai/start": make_page("Start", links=links)}
    pages.update({f"{BASE}/docs/ai/page{index}": make_page(f"Page {index}") for index in range(10)})
    fetcher = FakeFetcher(pages)

    await _crawl(fetcher, max_pages=3)

    assert len(fetcher.calls) == 3


async def test_permanent_failure_is_skipped_and_crawl_continues(caplog) -> None:
    fetcher = FakeFetcher(
        {
            f"{BASE}/docs/ai/start": make_page(
                "Start", links=[f"{BASE}/docs/ai/broken/", f"{BASE}/docs/ai/ok/"]
            ),
            f"{BASE}/docs/ai/ok": make_page("Ok"),
        },
        permanent_failures={f"{BASE}/docs/ai/broken"},
    )

    with caplog.at_level(logging.WARNING):
        pages = await _crawl(fetcher)

    assert [page.url for page in pages] == [f"{BASE}/docs/ai/start", f"{BASE}/docs/ai/ok"]
    assert "skipping page" in caplog.text
    assert fetcher.calls.count(f"{BASE}/docs/ai/broken") == 1  # not retried


async def test_transient_failure_is_retried_then_succeeds() -> None:
    fetcher = FakeFetcher(
        {f"{BASE}/docs/ai/start": make_page("Start")},
        transient_failures={f"{BASE}/docs/ai/start": 2},
    )

    pages = await _crawl(fetcher)

    assert len(pages) == 1
    assert fetcher.calls.count(f"{BASE}/docs/ai/start") == 3


async def test_transient_failure_gives_up_after_retries(caplog) -> None:
    fetcher = FakeFetcher(
        {f"{BASE}/docs/ai/start": make_page("Start")},
        transient_failures={f"{BASE}/docs/ai/start": 99},
    )

    with caplog.at_level(logging.WARNING):
        pages = await _crawl(fetcher)

    assert pages == []
    assert fetcher.calls.count(f"{BASE}/docs/ai/start") == 3
    assert "giving up after retries" in caplog.text


async def test_unexpected_fetch_error_does_not_end_the_crawl() -> None:
    class Boom(FakeFetcher):
        async def __call__(self, url: str) -> str:
            self.calls.append(url)
            raise RuntimeError("boom")

    pages = await _crawl(Boom({}))

    assert pages == []


async def test_extractor_failure_does_not_end_the_crawl() -> None:
    fetcher = FakeFetcher({f"{BASE}/docs/ai/start": make_page("Start")})

    def broken_extractor(html: str, url: str):
        raise ValueError("bad html")

    pages = await crawl(
        start_url=f"{BASE}/docs/ai/start/",
        max_pages=1,
        link_filter=lambda url: True,
        content_extractor=broken_extractor,
        fetcher=fetcher,
        retries=1,
        backoff_s=0.01,
    )

    assert pages == []


async def test_crawl_docs_uses_settings(settings) -> None:
    start = settings.start_url.rstrip("/")
    fetcher = FakeFetcher({start: make_page("Start")})

    pages = await crawl_docs(settings, fetcher=fetcher)

    assert [page.url for page in pages] == [start]


def test_extract_links_absolutises_and_dedupes() -> None:
    html = """
    <a href="/docs/ai/a">a</a>
    <a href="/docs/ai/a">a again</a>
    <a href="#top">top</a>
    <a href="mailto:someone@example.test">mail</a>
    <a href="https://other.test/x">other</a>
    """

    links = extract_links(html, "https://docs.example.test/docs/ai/start/")

    assert links == [
        "https://docs.example.test/docs/ai/a",
        "https://other.test/x",
    ]


def test_extract_doc_content_requires_main_and_minimum_length() -> None:
    assert extract_doc_content("<html><body><p>no main</p></body></html>", "u") is None
    assert extract_doc_content("<html><main>too short</main></html>", "u") is None
    page = extract_doc_content(make_page("Title"), "https://x.test/a")
    assert page is not None
    assert page.text.startswith("Title")


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://docs.pydantic.dev/docs/ai/overview/", True),
        ("https://docs.pydantic.dev/docs/validation/latest/", False),
        ("https://ai.pydantic.dev/", False),
        ("https://example.test/docs/ai/", False),
    ],
)
def test_is_doc_url(url: str, expected: bool) -> None:
    assert is_doc_url(url, "docs.pydantic.dev", "/docs/ai/") is expected


async def test_fetch_page_maps_http_status_to_error_types() -> None:
    """fetch_page is exercised against a stub response object, not the network."""
    from doc_crawl_agent.crawler.web_crawler import fetch_page

    class FakeResponse:
        def __init__(self, status: int, content_type: str = "text/html", body: bytes = b"") -> None:
            self.status = status
            self.headers = {"content-type": content_type}
            self.charset = "utf-8"
            self._body = body
            self.content = self

        async def iter_chunked(self, size: int):
            for start in range(0, len(self._body), size):
                yield self._body[start : start + size]

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    class FakeSession:
        def __init__(self, response: FakeResponse) -> None:
            self.response = response

        def get(self, *args, **kwargs):
            return self.response

    body = b"<html>" + b"x" * 200_000 + b"</html>"
    html = await fetch_page(FakeSession(FakeResponse(200, body=body)), "https://x.test")
    assert html == body.decode()  # every chunk is assembled, nothing truncated

    with pytest.raises(TransientFetchError):
        await fetch_page(FakeSession(FakeResponse(503)), "https://x.test")
    with pytest.raises(PermanentFetchError):
        await fetch_page(FakeSession(FakeResponse(404)), "https://x.test")
    with pytest.raises(PermanentFetchError):
        await fetch_page(FakeSession(FakeResponse(200, "application/pdf")), "https://x.test")
    with pytest.raises(PermanentFetchError):
        await fetch_page(
            FakeSession(FakeResponse(200, body=b"x" * 2000)), "https://x.test", max_bytes=1000
        )


@pytest.mark.network
async def test_live_crawl_of_pydantic_ai_docs() -> None:
    """Real crawl against the live site; only runs with --run-network."""
    from doc_crawl_agent.config import Settings

    settings = Settings(max_pages=3, max_concurrency=3, max_retries=2)
    pages = await crawl_docs(settings)

    assert pages, "expected at least one page from the live documentation site"
    assert all(page.url.startswith("https://pydantic.dev/docs/ai") for page in pages)
