"""Shared fixtures. Nothing here touches the network or a model server."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable

import pytest

from doc_crawl_agent.config import Settings
from doc_crawl_agent.crawler.web_crawler import PermanentFetchError, TransientFetchError

PAGE_TEMPLATE = """<html><head><title>{title}</title></head><body>
<nav><a href="/docs/ai/nav-only/">nav</a></nav>
<main><h1>{title}</h1><p>{body}</p></main>
{links}
</body></html>"""


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-network",
        action="store_true",
        default=False,
        help="also run tests marked network (they hit the real documentation site)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: Iterable[pytest.Item]) -> None:
    if config.getoption("--run-network"):
        return
    skip = pytest.mark.skip(reason="network test; pass --run-network to run it")
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Keep the developer's own env vars and .env file out of the tests."""
    for key in list(os.environ):
        if key.startswith("DOC_CRAWL_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def settings(tmp_path) -> Settings:
    """Settings pointing at a throwaway store, with fast retries."""
    return Settings(
        persist_dir=tmp_path / "chroma",
        collection_name="test-docs",
        start_url="https://docs.example.test/docs/ai/start/",
        allowed_host="docs.example.test",
        path_prefix="/docs/ai/",
        max_pages=5,
        max_concurrency=2,
        chunk_size=200,
        chunk_overlap=20,
        embed_batch_size=2,
        max_retries=2,
        retry_backoff_s=0.01,
    )


def make_page(title: str, body: str = "", links: Iterable[str] = ()) -> str:
    """A documentation page big enough to pass the extractor's minimum length."""
    filler = " ".join(f"word{index}" for index in range(60))
    anchors = "\n".join(f'<a href="{href}">{href}</a>' for href in links)
    return PAGE_TEMPLATE.format(title=title, body=f"{body} {filler}", links=anchors)


class FakeFetcher:
    """A fetcher backed by a dict of URL -> HTML, recording what it was asked for."""

    def __init__(
        self,
        pages: dict[str, str],
        *,
        transient_failures: dict[str, int] | None = None,
        permanent_failures: set[str] | None = None,
    ) -> None:
        self.pages = pages
        self.transient_failures = dict(transient_failures or {})
        self.permanent_failures = set(permanent_failures or ())
        self.calls: list[str] = []

    async def __call__(self, url: str) -> str:
        self.calls.append(url)
        if url in self.permanent_failures:
            raise PermanentFetchError(f"HTTP 404 for {url}")
        remaining = self.transient_failures.get(url, 0)
        if remaining > 0:
            self.transient_failures[url] = remaining - 1
            raise TransientFetchError(f"HTTP 503 for {url}")
        if url not in self.pages:
            raise AssertionError(f"unexpected fetch of {url}")
        return self.pages[url]


@pytest.fixture
def fake_fetcher() -> Callable[..., FakeFetcher]:
    return FakeFetcher
