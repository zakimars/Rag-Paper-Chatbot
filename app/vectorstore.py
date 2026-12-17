"""Wrapper tipis di atas Qdrant: buat collection, upsert chunk, dan search."""
from __future__ import annotations

import uuid
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from app.chunking import Chunk


@dataclass
class SearchHit:
    text: str
    source: str
    page: int
    score: float  # skor cosine dari embedding
    rerank_score: float | None = None  # skor cross-encoder (jika re-ranker aktif)
    bm25_score: float | None = None  # skor BM25 (jika hybrid search aktif)
    fused_score: float | None = None  # skor gabungan RRF (jika hybrid search aktif)
    doc_header: str = ""  # judul + penulis dokumen asal (kosong untuk data yang di-ingest sebelum fitur ini)


def make_client(url: str = "", path: str = "") -> QdrantClient:
    if url:
        return QdrantClient(url=url)
    if path == ":memory:":
        return QdrantClient(":memory:")
    return QdrantClient(path=path)


class VectorStore:
    def __init__(self, client: QdrantClient, collection: str, dim: int):
        self.client = client
        self.collection = collection
        self.dim = dim

    def ensure_collection(self, recreate: bool = False) -> None:
        exists = self.client.collection_exists(self.collection)
        if exists and recreate:
            self.client.delete_collection(self.collection)
            exists = False
        if not exists:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=models.VectorParams(size=self.dim, distance=models.Distance.COSINE),
            )

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]], batch_size: int = 128) -> int:
        points = [
            models.PointStruct(
                id=str(uuid.UUID(c.id)),  # md5 hex -> UUID valid untuk Qdrant
                vector=v,
                payload={"text": c.text, "source": c.source, "page": c.page, "chunk_index": c.chunk_index,
                         "doc_header": c.doc_header},
            )
            for c, v in zip(chunks, vectors, strict=True)
        ]
        for i in range(0, len(points), batch_size):
            self.client.upsert(self.collection, points=points[i : i + batch_size])
        return len(points)

    def search(self, vector: list[float], top_k: int = 5, source: str | None = None) -> list[SearchHit]:
        flt = None
        if source:
            flt = models.Filter(must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))])
        res = self.client.query_points(
            self.collection, query=vector, limit=top_k, query_filter=flt, with_payload=True
        )
        return [
            SearchHit(text=p.payload["text"], source=p.payload["source"], page=p.payload["page"], score=p.score,
                      doc_header=p.payload.get("doc_header", ""))
            for p in res.points
        ]

    def delete_source(self, source: str) -> None:
        """Hapus semua chunk milik satu file (dipakai sebelum ingest ulang dan untuk membersihkan file lama)."""
        if not self.client.collection_exists(self.collection):
            return
        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))])
            ),
        )

    def count(self) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        return self.client.count(self.collection).count

    def iter_chunks(self, batch: int = 512) -> list[dict]:
        """Ambil semua chunk (teks + metadata, tanpa vektor) untuk membangun indeks BM25."""
        if not self.client.collection_exists(self.collection):
            return []
        out: list[dict] = []
        offset = None
        while True:
            pts, offset = self.client.scroll(self.collection, limit=batch, offset=offset,
                                             with_payload=["text", "source", "page", "doc_header"],
                                             with_vectors=False)
            out.extend({"text": p.payload["text"], "source": p.payload["source"], "page": p.payload["page"],
                        "doc_header": p.payload.get("doc_header", "")} for p in pts)
            if offset is None:
                return out

    def list_sources(self) -> list[str]:
        if not self.client.collection_exists(self.collection):
            return []
        sources: set[str] = set()
        offset = None
        while True:
            pts, offset = self.client.scroll(
                self.collection, limit=256, offset=offset, with_payload=["source"], with_vectors=False
            )
            sources.update(p.payload["source"] for p in pts)
            if offset is None:
                break
        return sorted(sources)
