"""Konfigurasi terpusat. Semua nilai bisa di-override lewat environment variable / file .env."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    # LLM (Gemini). Cek nama model terbaru di https://ai.google.dev/gemini-api/docs/models
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "gemini-3.5-flash"))
    llm_temperature: float = field(default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.2")))

    # Embedding: model multilingual (Indonesia + Inggris), jalan lokal & gratis
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
    )

    # Vector DB (Qdrant). Kalau QDRANT_URL kosong -> mode lokal (file di folder qdrant_data/)
    qdrant_url: str = field(default_factory=lambda: os.getenv("QDRANT_URL", ""))
    qdrant_path: str = field(default_factory=lambda: os.getenv("QDRANT_PATH", str(ROOT_DIR / "qdrant_data")))
    collection: str = field(default_factory=lambda: os.getenv("QDRANT_COLLECTION", "docs"))

    # Chunking & retrieval
    chunk_size: int = field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "900")))
    chunk_overlap: int = field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "150")))
    top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K", "5")))
    min_score: float = field(default_factory=lambda: float(os.getenv("MIN_SCORE", "0.75")))

    # Re-ranker (opsional). Kosongkan untuk mematikan. Contoh: cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
    reranker_model: str = field(default_factory=lambda: os.getenv("RERANKER_MODEL", ""))
    rerank_candidates: int = field(default_factory=lambda: int(os.getenv("RERANK_CANDIDATES", "20")))

    # Mode retrieval: "dense" (embedding saja) atau "hybrid" (embedding + BM25, digabung dengan RRF)
    retrieval_mode: str = field(default_factory=lambda: os.getenv("RETRIEVAL_MODE", "dense").lower())

    # Mode demo publik (mis. Hugging Face Spaces): upload dimatikan dan pemakaian dibatasi untuk melindungi kuota API
    demo_mode: bool = field(default_factory=lambda: os.getenv("DEMO_MODE", "0").lower() in ("1", "true", "yes"))
    demo_daily_limit: int = field(default_factory=lambda: int(os.getenv("DEMO_DAILY_LIMIT", "200")))
    demo_max_questions: int = field(default_factory=lambda: int(os.getenv("DEMO_MAX_QUESTIONS", "10")))

    docs_dir: str = field(default_factory=lambda: os.getenv("DOCS_DIR", str(ROOT_DIR / "data" / "docs")))


settings = Settings()
