"""REST API. Jalankan: uvicorn app.api:app --reload  -> dokumentasi di http://127.0.0.1:8000/docs"""
from __future__ import annotations

import logging
from datetime import date
import shutil
import tempfile
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from app.chunking import SUPPORTED
from app.config import settings
from app.ingest import ingest_paths
from app.rag import RAGPipeline
from app.vectorstore import VectorStore, make_client

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("rag-api")



@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Memuat model embedding & vector DB...")
    get_pipeline()  # warm-up: model dimuat sekali saat startup, bukan saat request pertama
    log.info("Siap menerima request.")
    yield


app = FastAPI(title="RAG Chatbot API", version="0.1.0", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@lru_cache(maxsize=1)
def get_pipeline() -> RAGPipeline:
    from app.embeddings import get_embedder
    from app.llm import get_llm

    embedder = get_embedder()
    store = VectorStore(make_client(settings.qdrant_url, settings.qdrant_path), settings.collection, embedder.dim)
    store.ensure_collection()
    from app.reranker import get_reranker

    return RAGPipeline(embedder, store, get_llm(), top_k=settings.top_k, min_score=settings.min_score,
                       reranker=get_reranker(settings.reranker_model),
                       rerank_candidates=settings.rerank_candidates,
                       retrieval_mode=settings.retrieval_mode)


class Turn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    history: list[Turn] = []
    source: str | None = Field(default=None, description="Batasi pencarian ke satu file (opsional)")


# Penghitung pemakaian harian untuk mode demo (in-memory: reset saat server restart, cukup untuk demo publik)
_usage: dict[str, int] = {}


def _check_daily_limit() -> None:
    if not settings.demo_mode or settings.demo_daily_limit <= 0:
        return
    today = date.today().isoformat()
    for d in [d for d in _usage if d != today]:
        del _usage[d]
    if _usage.get(today, 0) >= settings.demo_daily_limit:
        raise HTTPException(429, "Batas pertanyaan harian untuk demo ini sudah tercapai. Silakan coba lagi besok.")
    _usage[today] = _usage.get(today, 0) + 1


@app.get("/health")
def health(rag: RAGPipeline = Depends(get_pipeline)) -> dict:
    return {"status": "ok", "chunks": rag.store.count(), "model": settings.llm_model,
            "reranker": settings.reranker_model or None, "retrieval_mode": rag.retrieval_mode,
            "demo_mode": settings.demo_mode,
            "max_questions_per_session": settings.demo_max_questions if settings.demo_mode else 0,
            "bm25_chunks": len(rag.bm25) if rag.bm25 is not None else None}


@app.get("/sources")
def sources(rag: RAGPipeline = Depends(get_pipeline)) -> dict:
    return {"sources": rag.store.list_sources()}


@app.post("/ask")
def ask(req: AskRequest, rag: RAGPipeline = Depends(get_pipeline)) -> dict:
    _check_daily_limit()
    try:
        res = rag.ask(req.question, [t.model_dump() for t in req.history], source=req.source)
    except Exception as e:  # noqa: BLE001
        log.exception("Gagal menjawab")
        raise HTTPException(status_code=502, detail=f"LLM error: {e}") from e
    log.info("ask latency=%sms sources=%d q=%r", res.latency_ms, len(res.sources), req.question[:80])
    return res.to_dict()


@app.post("/ingest")
async def ingest(files: list[UploadFile] = File(...), rag: RAGPipeline = Depends(get_pipeline)) -> dict:
    if settings.demo_mode:
        raise HTTPException(403, "Upload dokumen dinonaktifkan di mode demo.")
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for f in files:
            name = Path(f.filename or "").name  # cegah path traversal
            if Path(name).suffix.lower() not in SUPPORTED:
                raise HTTPException(400, f"Format tidak didukung: {name}")
            dest = Path(tmp) / name
            with dest.open("wb") as out:
                shutil.copyfileobj(f.file, out)
            paths.append(dest)
        stats = ingest_paths(paths, rag.embedder, rag.store, settings.chunk_size, settings.chunk_overlap)
    if rag.retrieval_mode == "hybrid":
        rag.refresh_bm25()  # dokumen baru harus ikut masuk indeks BM25
    return stats
