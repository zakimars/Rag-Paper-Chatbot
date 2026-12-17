"""Pipeline RAG: query -> embed -> retrieve -> filter -> prompt -> LLM -> jawaban + sitasi."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from app.embeddings import Embedder
from app.llm import LLM
from app.vectorstore import SearchHit, VectorStore

SYSTEM_PROMPT = """Kamu adalah asisten yang menjawab pertanyaan HANYA berdasarkan konteks dokumen yang diberikan.

Aturan:
1. Jawab dalam bahasa yang sama dengan pertanyaan pengguna.
2. Gunakan hanya informasi dari KONTEKS. Jangan mengarang angka, nama register, atau spesifikasi.
3. Setiap klaim penting diberi sitasi dalam format [n], sesuai nomor konteks.
4. Jika konteks tidak cukup untuk menjawab, katakan dengan jujur bahwa informasinya tidak ada di dokumen.
5. Jawab ringkas dan terstruktur; gunakan poin atau langkah bila membantu."""

NO_CONTEXT_ANSWER = (
    "Maaf, saya tidak menemukan informasi yang relevan di dokumen yang tersedia untuk menjawab pertanyaan ini."
)


@dataclass
class Source:
    n: int
    source: str
    page: int
    score: float
    snippet: str


@dataclass
class RAGResponse:
    answer: str
    sources: list[Source]
    latency_ms: int
    # teks chunk LENGKAP yang dibaca LLM (dipakai evaluasi); tidak dikirim lewat API agar respons tetap ringan
    contexts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("contexts")
        return d


def format_history(history: list[dict] | None, max_turns: int = 3) -> str:
    if not history:
        return ""
    lines = []
    for turn in history[-max_turns * 2 :]:
        role = "Pengguna" if turn.get("role") == "user" else "Asisten"
        lines.append(f"{role}: {turn.get('content', '')}")
    return "RIWAYAT PERCAKAPAN:\n" + "\n".join(lines) + "\n\n"


def _label(h: SearchHit) -> str:
    """Label konteks. Judul/penulis dokumen ikut ditampilkan agar LLM bisa mengaitkan chunk dengan paper yang
    ditanyakan (mis. "Lewis et al."), karena isi chunk paper itu sendiri jarang menyebut nama penulisnya."""
    doc = f"; dokumen: {h.doc_header}" if getattr(h, "doc_header", "") else ""
    return f"(sumber: {h.source}, hal. {h.page}{doc})"


def build_prompt(question: str, hits: list[SearchHit], history: list[dict] | None = None) -> str:
    ctx = "\n\n".join(f"[{i}] {_label(h)}\n{h.text}" for i, h in enumerate(hits, 1))
    return f"{format_history(history)}KONTEKS:\n{ctx}\n\nPERTANYAAN: {question}\n\nJAWABAN:"


class RAGPipeline:
    def __init__(self, embedder: Embedder, store: VectorStore, llm: LLM, top_k: int = 5, min_score: float = 0.0,
                 reranker=None, rerank_candidates: int = 20, retrieval_mode: str = "dense", bm25=None):
        self.embedder = embedder
        self.store = store
        self.llm = llm
        self.top_k = top_k
        self.min_score = min_score
        self.reranker = reranker
        self.rerank_candidates = rerank_candidates  # jumlah kandidat per tahap saat re-ranker/hybrid aktif
        if retrieval_mode not in ("dense", "hybrid"):
            raise ValueError(f"RETRIEVAL_MODE harus 'dense' atau 'hybrid', bukan {retrieval_mode!r}")
        self.retrieval_mode = retrieval_mode
        self.bm25 = bm25
        if retrieval_mode == "hybrid" and self.bm25 is None:
            self.refresh_bm25()

    def refresh_bm25(self) -> None:
        """Bangun ulang indeks BM25 dari isi vector DB (dipanggil saat start dan setelah ingest)."""
        from app.bm25 import BM25Index

        self.bm25 = BM25Index().build(self.store.iter_chunks())

    def retrieve(self, question: str, top_k: int | None = None, source: str | None = None) -> list[SearchHit]:
        """Tahap 1: kandidat dari embedding (+ BM25 jika hybrid, digabung RRF).
        Tahap 2 (opsional): re-ranker mengurutkan ulang. Hasil: top_k chunk."""
        from app.bm25 import rrf_fuse

        k = top_k or self.top_k
        hybrid = self.retrieval_mode == "hybrid"
        n_candidates = max(self.rerank_candidates, k) if (self.reranker or hybrid) else k

        vec = self.embedder.embed_query(question)
        dense = self.store.search(vec, top_k=n_candidates, source=source)
        # Guardrail memakai skor embedding: kalau tidak ada chunk yang cukup mirip, anggap di luar topik.
        # (BM25 tidak dipakai untuk memutuskan ini, karena kata umum bisa cocok di dokumen yang tidak relevan.)
        dense = [h for h in dense if h.score >= self.min_score]
        if not dense:
            return []
        hits = dense
        if hybrid and self.bm25 is not None:
            keyword = self.bm25.search(question, top_k=n_candidates, source=source)
            hits = rrf_fuse([dense, keyword], limit=n_candidates)
        if self.reranker and hits:
            hits = self.reranker.rerank(question, hits)
        return hits[:k]

    def ask(self, question: str, history: list[dict] | None = None, source: str | None = None) -> RAGResponse:
        t0 = time.perf_counter()
        hits = self.retrieve(question, source=source)
        if not hits:
            # Guardrail: jangan panggil LLM tanpa konteks -> mencegah halusinasi
            return RAGResponse(NO_CONTEXT_ANSWER, [], int((time.perf_counter() - t0) * 1000))
        answer = self.llm.generate(SYSTEM_PROMPT, build_prompt(question, hits, history))
        sources = [
            Source(n=i, source=h.source, page=h.page, score=round(h.score, 4), snippet=h.text[:300])
            for i, h in enumerate(hits, 1)
        ]
        return RAGResponse(answer, sources, int((time.perf_counter() - t0) * 1000), [h.text for h in hits])
