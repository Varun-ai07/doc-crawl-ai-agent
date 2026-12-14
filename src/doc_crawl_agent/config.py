"""Application settings, loaded from the environment (and an optional .env file)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_START_URL = "https://pydantic.dev/docs/ai/overview/"
DEFAULT_ALLOWED_HOST = "pydantic.dev"
DEFAULT_PATH_PREFIX = "/docs/ai/"


class Settings(BaseSettings):
    """Every knob the pipeline reads. Override with ``DOC_CRAWL_<NAME>`` env vars."""

    model_config = SettingsConfigDict(
        env_prefix="DOC_CRAWL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---- crawl target ----
    start_url: str = DEFAULT_START_URL
    allowed_host: str = DEFAULT_ALLOWED_HOST
    path_prefix: str = DEFAULT_PATH_PREFIX
    max_pages: int = Field(default=50, ge=1, le=2000)
    max_concurrency: int = Field(default=8, ge=1, le=32)
    request_delay_s: float = Field(default=0.0, ge=0.0, le=60.0)
    request_timeout_s: float = Field(default=20.0, gt=0.0, le=120.0)
    max_page_bytes: int = Field(default=5_000_000, ge=10_000)
    max_retries: int = Field(default=3, ge=1, le=10)
    retry_backoff_s: float = Field(default=0.5, ge=0.0, le=30.0)
    user_agent: str = "doc-crawl-agent/2.0 (+https://github.com/Varun-ai07/doc-crawl-ai-agent)"

    # ---- chunking ----
    chunk_size: int = Field(default=500, ge=50, le=8000)
    chunk_overlap: int = Field(default=50, ge=0, le=4000)
    embed_batch_size: int = Field(default=16, ge=1, le=256)

    # ---- storage ----
    persist_dir: Path = Path("data/chroma")
    collection_name: str = "documentation"

    # ---- local models ----
    ollama_host: str = "http://localhost:11434"
    embedding_model: str = "nomic-embed-text"
    chat_model: str = "llama3.2"
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    top_k: int = Field(default=5, ge=1, le=20)
    # Cosine distance above which a chunk is treated as unrelated to the question.
    # 0 disables the gate. Calibrated against nomic-embed-text on the docs index.
    max_distance: float = Field(default=0.0, ge=0.0, le=2.0)
    # Keep the context focused: at most this many chunks from one page.
    max_chunks_per_source: int = Field(default=2, ge=1, le=10)
    # Share of an answer's content words that must appear in the retrieved context.
    # Below this, the answer is treated as ungrounded and replaced with a refusal.
    # 0 disables the check.
    min_grounding: float = Field(default=0.5, ge=0.0, le=1.0)

    # ---- logging ----
    log_level: str = "INFO"
    log_format: Literal["text", "json"] = "text"

    @field_validator("start_url")
    @classmethod
    def _check_start_url(cls, value: str) -> str:
        parsed = urlparse(value)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"start_url must be an absolute http(s) URL, got {value!r}")
        return value

    @field_validator("path_prefix")
    @classmethod
    def _check_prefix(cls, value: str) -> str:
        if not value.startswith("/"):
            raise ValueError("path_prefix must start with '/'")
        return value

    @field_validator("log_level")
    @classmethod
    def _check_level(cls, value: str) -> str:
        level = value.upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError(f"unsupported log_level {value!r}")
        return level

    @model_validator(mode="after")
    def _check_overlap(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self

    @property
    def collection(self) -> str:
        """Chroma collection name."""
        return self.collection_name
