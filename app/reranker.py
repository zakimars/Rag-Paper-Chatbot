"""Re-ranker (cross-encoder): mengurutkan ulang kandidat hasil retrieval dengan model yang lebih teliti.

Kenapa perlu?
- Embedding (bi-encoder) mengubah pertanyaan dan dokumen menjadi vektor SECARA TERPISAH, lalu
  membandingkannya. Cepat, tapi kasar.
- Cross-encoder membaca pertanyaan DAN chunk SEKALIGUS, sehingga lebih paham apakah chunk itu
  benar-benar menjawab pertanyaan. Lebih akurat, tapi lebih lambat, jadi hanya dipakai pada
  ~20 kandidat teratas dari embedding.

Default: cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 (multilingual, cukup ringan untuk CPU).
"""
from __future__ import annotations

from dataclasses import replace
from typing import Protocol

from app.vectorstore import SearchHit


class Reranker(Protocol):
    name: str

    def rerank(self, question: str, hits: list[SearchHit]) -> list[SearchHit]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str, max_length: int = 512):
        from sentence_transformers import CrossEncoder  # import di sini agar test tidak butuh torch

        self.name = model_name
        self.model = CrossEncoder(model_name, max_length=max_length)

    def rerank(self, question: str, hits: list[SearchHit]) -> list[SearchHit]:
        if not hits:
            return []
        scores = self.model.predict([(question, h.text) for h in hits], show_progress_bar=False)
        ranked = sorted(zip(hits, scores), key=lambda pair: float(pair[1]), reverse=True)
        return [replace(h, rerank_score=float(s)) for h, s in ranked]


def get_reranker(model_name: str) -> Reranker | None:
    """Kosongkan RERANKER_MODEL di .env untuk mematikan re-ranker."""
    return CrossEncoderReranker(model_name) if model_name else None
