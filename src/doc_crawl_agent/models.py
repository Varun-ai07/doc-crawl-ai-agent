"""Data that moves between pipeline stages."""

from __future__ import annotations

from pydantic import BaseModel, Field


class CrawledPage(BaseModel):
    """One documentation page, text extracted from its main content block."""

    url: str
    text: str = Field(min_length=1)

    @property
    def char_count(self) -> int:
        return len(self.text)


class TextChunk(BaseModel):
    """A slice of one page, with the metadata needed to cite it."""

    url: str
    chunk_id: int = Field(ge=0)
    text: str = Field(min_length=1)

    @property
    def id(self) -> str:
        """Stable vector-store id, unique per (page, chunk)."""
        return f"{self.url}::chunk_{self.chunk_id}"


class EmbeddedChunk(TextChunk):
    """A chunk plus its embedding vector."""

    embedding: list[float] = Field(min_length=1)


class Source(BaseModel):
    """Where an answer came from."""

    url: str
    chunk_id: int
    distance: float | None = None
    text: str | None = None


class RetrievedChunk(TextChunk):
    """A chunk returned by similarity search."""

    distance: float | None = None

    def as_source(self, with_text: bool = False) -> Source:
        return Source(
            url=self.url,
            chunk_id=self.chunk_id,
            distance=self.distance,
            text=self.text if with_text else None,
        )


class Answer(BaseModel):
    """The assistant's reply and the chunks it was allowed to use."""

    text: str
    sources: list[Source] = Field(default_factory=list)


class BuildResult(BaseModel):
    """Outcome of one indexing run."""

    pages: int
    chunks: int
    stored: int
    persist_dir: str
    collection: str
