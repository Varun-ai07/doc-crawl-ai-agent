"""Settings: defaults, env overrides, validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from doc_crawl_agent.config import (
    DEFAULT_ALLOWED_HOST,
    DEFAULT_PATH_PREFIX,
    DEFAULT_START_URL,
    Settings,
)


def test_defaults_point_at_the_current_pydantic_ai_docs() -> None:
    settings = Settings()
    assert settings.start_url == DEFAULT_START_URL
    assert settings.allowed_host == DEFAULT_ALLOWED_HOST
    assert settings.path_prefix == DEFAULT_PATH_PREFIX
    assert settings.embedding_model == "nomic-embed-text"
    assert settings.chat_model == "llama3.2"
    assert settings.top_k == 5


def test_env_vars_override_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOC_CRAWL_MAX_PAGES", "7")
    monkeypatch.setenv("DOC_CRAWL_EMBEDDING_MODEL", "mxbai-embed-large")
    monkeypatch.setenv("DOC_CRAWL_LOG_FORMAT", "json")

    settings = Settings()
    assert settings.max_pages == 7
    assert settings.embedding_model == "mxbai-embed-large"
    assert settings.log_format == "json"


def test_dotenv_file_is_read(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / ".env").write_text("DOC_CRAWL_CHAT_MODEL=qwen3:8b\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert Settings().chat_model == "qwen3:8b"


def test_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValidationError, match="chunk_overlap"):
        Settings(chunk_size=100, chunk_overlap=100)


def test_start_url_must_be_absolute() -> None:
    with pytest.raises(ValidationError, match="absolute http"):
        Settings(start_url="/docs/ai/")


def test_path_prefix_must_start_with_slash() -> None:
    with pytest.raises(ValidationError, match="path_prefix"):
        Settings(path_prefix="docs/ai/")


def test_unknown_log_level_is_rejected() -> None:
    with pytest.raises(ValidationError, match="log_level"):
        Settings(log_level="LOUD")


def test_log_level_is_normalised() -> None:
    assert Settings(log_level="debug").log_level == "DEBUG"
