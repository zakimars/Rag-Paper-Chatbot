"""Embedding model. Default: intfloat/multilingual-e5-small (384 dimensi, mendukung Bahasa Indonesia).

Model E5 butuh prefix "query: " untuk pertanyaan dan "passage: " untuk dokumen.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Protocol


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class E5Embedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # import di sini agar test tidak butuh torch

        self.model = SentenceTransformer(model_name)
        # sentence-transformers versi baru mengganti nama method ini
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = get_dim()
        self._use_prefix = "e5" in model_name.lower()

    def _encode(self, texts: list[str]) -> list[list[float]]:
        vecs = self.model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
        return vecs.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self._use_prefix:
            texts = [f"passage: {t}" for t in texts]
        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._encode([f"query: {text}" if self._use_prefix else text])[0]


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    from app.config import settings

    return E5Embedder(settings.embedding_model)
