"""C2: storage layer. The rest of the code talks to `VectorStore`, never to Qdrant directly,
so the backend can be swapped (FAISS, MongoDB Atlas Vector Search) by adding another class.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np
from qdrant_client import QdrantClient, models

from svs.embeddings import IndexPoint

if TYPE_CHECKING:
    from svs.config import Settings


@dataclass(frozen=True)
class Hit:
    """One search hit: point id, cosine similarity (higher is better) and the stored payload."""

    id: str
    score: float
    payload: dict


class VectorStore(Protocol):
    def ensure_collection(self, dim: int) -> None: ...

    def upsert(self, points: Sequence[IndexPoint]) -> None: ...

    def search(
        self, vector: np.ndarray, k: int = 10, video_id: str | Sequence[str] | None = None
    ) -> list[Hit]: ...

    def count(self) -> int: ...

    def close(self) -> None: ...


class QdrantStore:
    """One Qdrant collection (= one model + vector mode, see `Settings.collection_name`)."""

    def __init__(self, client: QdrantClient, collection: str, batch_size: int = 256):
        self.client = client
        self.collection = collection
        self.batch_size = batch_size

    @classmethod
    def from_settings(cls, settings: Settings) -> QdrantStore:
        """Embedded local mode if SVS_QDRANT_PATH is set (no Docker), else the Qdrant server."""
        if settings.qdrant_path is not None:
            client = QdrantClient(path=str(settings.qdrant_path))
        else:
            key = settings.qdrant_api_key
            client = QdrantClient(
                url=settings.qdrant_url,
                api_key=key.get_secret_value() if key else None,
                timeout=60,
            )
        return cls(client, settings.collection_name)

    def ensure_collection(self, dim: int) -> None:
        """Create the collection if missing. An existing one must have the same dimension."""
        if self.client.collection_exists(self.collection):
            info = self.client.get_collection(self.collection)
            existing = info.config.params.vectors.size
            if existing != dim:
                raise ValueError(
                    f"collection {self.collection!r} has dim {existing}, model gives {dim}; "
                    "a different model needs its own collection"
                )
            return
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )
        # keyword index: makes "search only inside this video" filters fast on big collections.
        # Local mode has no payload indexes and warns about it; that's expected, so silence it.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Payload indexes have no effect")
            self.client.create_payload_index(
                self.collection, "video_id", field_schema=models.PayloadSchemaType.KEYWORD
            )

    def upsert(self, points: Sequence[IndexPoint]) -> None:
        """Write in batches. Same id = overwrite, so re-indexing never duplicates points."""
        for i in range(0, len(points), self.batch_size):
            batch = points[i : i + self.batch_size]
            self.client.upsert(
                self.collection,
                points=[
                    models.PointStruct(id=p.id, vector=p.vector.tolist(), payload=p.payload)
                    for p in batch
                ],
                wait=True,
            )

    def search(
        self,
        vector: np.ndarray,
        k: int = 10,
        video_id: str | Sequence[str] | None = None,
        exact: bool = False,
    ) -> list[Hit]:
        """Top-k nearest points by cosine similarity, optionally inside one or several videos.

        `exact=True` skips the HNSW graph and compares with every point (slow, but the true
        answer): used to measure how much the approximate search loses.
        """
        query_filter = None
        if video_id is not None:
            if isinstance(video_id, str):
                match = models.MatchValue(value=video_id)
            else:
                match = models.MatchAny(any=list(video_id))
            query_filter = models.Filter(must=[models.FieldCondition(key="video_id", match=match)])
        res = self.client.query_points(
            self.collection,
            query=np.asarray(vector, dtype=np.float32).tolist(),
            limit=k,
            query_filter=query_filter,
            search_params=models.SearchParams(exact=True) if exact else None,
            with_payload=True,
        )
        return [Hit(str(p.id), float(p.score), p.payload or {}) for p in res.points]

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    def iter_points(self, batch: int = 1024) -> Iterator[list[IndexPoint]]:
        """All points in pages of `batch`, with ids, vectors and payloads (scroll API)."""
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection, limit=batch, offset=offset, with_payload=True, with_vectors=True
            )
            yield [
                IndexPoint(str(p.id), np.asarray(p.vector, dtype=np.float32), p.payload or {})
                for p in points
            ]
            if offset is None:
                break

    def all_points(self, batch: int = 2048) -> tuple[list[dict], np.ndarray]:
        """Every point's payload and vector (for exact evaluation and benchmarks)."""
        pages = list(self.iter_points(batch))
        payloads = [p.payload for page in pages for p in page]
        vectors = [p.vector for page in pages for p in page]
        return payloads, np.asarray(vectors, dtype=np.float32).reshape(len(vectors), -1)

    def dim(self) -> int:
        return self.client.get_collection(self.collection).config.params.vectors.size

    def close(self) -> None:
        """Release the client. Local mode holds a file lock until this is called."""
        self.client.close()


def copy_points(source: QdrantStore, target: QdrantStore, batch: int = 1024) -> int:
    """Copy every point (same ids, vectors, payloads) from one store to another. Idempotent."""
    target.ensure_collection(source.dim())
    copied = 0
    for page in source.iter_points(batch):
        target.upsert(page)
        copied += len(page)
    return copied
