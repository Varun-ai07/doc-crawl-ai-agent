"""Persistent Chroma collection holding chunk text, metadata and vectors."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import chromadb
from chromadb.api.models.Collection import Collection

from doc_crawl_agent.models import EmbeddedChunk, RetrievedChunk

logger = logging.getLogger(__name__)

_UPSERT_BATCH = 256


class ChromaStore:
    """A single Chroma collection on disk, using cosine distance."""

    def __init__(
        self, persist_dir: Path | str = "data/chroma", collection_name: str = "documentation"
    ):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection: Collection = self._client.get_or_create_collection(
            name=collection_name,
            configuration={"hnsw": {"space": "cosine"}},
        )

    @property
    def count(self) -> int:
        """Number of chunks currently indexed."""
        return self._collection.count()

    def upsert(self, chunks: Sequence[EmbeddedChunk]) -> int:
        """Insert or replace chunks by id. Re-running an index does not duplicate rows."""
        if not chunks:
            return 0
        for start in range(0, len(chunks), _UPSERT_BATCH):
            batch = list(chunks[start : start + _UPSERT_BATCH])
            self._collection.upsert(
                ids=[chunk.id for chunk in batch],
                embeddings=[chunk.embedding for chunk in batch],
                documents=[chunk.text for chunk in batch],
                metadatas=[{"url": chunk.url, "chunk_id": chunk.chunk_id} for chunk in batch],
            )
        logger.info("upserted chunks", extra={"chunks": len(chunks), "total": self.count})
        return len(chunks)

    def search(self, query_embedding: Sequence[float], k: int = 5) -> list[RetrievedChunk]:
        """Return the ``k`` nearest chunks to a query vector."""
        if self.count == 0:
            return []
        result = self._collection.query(
            query_embeddings=[list(query_embedding)],
            n_results=min(k, self.count),
            include=["documents", "metadatas", "distances"],
        )
        ids = result["ids"][0] if result["ids"] else []
        documents = (result["documents"] or [[]])[0]
        metadatas = (result["metadatas"] or [[]])[0]
        distances = (result["distances"] or [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for position, _doc_id in enumerate(ids):
            metadata = metadatas[position] or {}
            retrieved.append(
                RetrievedChunk(
                    url=str(metadata.get("url", "unknown")),
                    chunk_id=int(metadata.get("chunk_id", 0)),
                    text=documents[position] or "",
                    distance=float(distances[position]) if distances else None,
                )
            )
        return retrieved

    def reset(self) -> None:
        """Drop the collection so the next index starts clean."""
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            configuration={"hnsw": {"space": "cosine"}},
        )
        logger.info("collection reset", extra={"collection": self.collection_name})
