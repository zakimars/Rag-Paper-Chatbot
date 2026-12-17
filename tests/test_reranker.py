"""Test re-ranker dengan cross-encoder palsu (tanpa download model)."""
import csv

from app.chunking import Chunk
from app.rag import RAGPipeline
from app.vectorstore import VectorStore, make_client
from eval.run_eval import append_history
from tests.test_rag import FakeEmbedder, FakeLLM

DOCS = {
    # dokumen "pengutip" yang mirip secara kata-kata, tapi bukan sumber asli
    "survey.txt": "RAG generator model RAG generator model RAG survey overview many systems.",
    "original.txt": "We use BART-large as the generator model in RAG with 400M parameters.",
    "other.txt": "Graph based retrieval for multi hop question answering.",
}


class KeywordReranker:
    """Cross-encoder palsu: chunk yang memuat jawaban sebenarnya ('BART') diberi skor tertinggi."""

    name = "fake-cross-encoder"

    def __init__(self):
        self.seen = 0

    def rerank(self, question, hits):
        from dataclasses import replace

        self.seen = len(hits)
        scored = [replace(h, rerank_score=10.0 if "BART" in h.text else 0.0) for h in hits]
        return sorted(scored, key=lambda h: h.rerank_score, reverse=True)


def make_pipeline(reranker=None, candidates=3, min_score=0.0):
    emb = FakeEmbedder()
    store = VectorStore(make_client(path=":memory:"), "t", emb.dim)
    store.ensure_collection()
    for name, text in DOCS.items():
        store.upsert([Chunk(text, name, 1, 0)], emb.embed_documents([text]))
    return RAGPipeline(emb, store, FakeLLM(), top_k=1, min_score=min_score, reranker=reranker,
                       rerank_candidates=candidates)


def test_without_reranker_dense_ranking_wins():
    hits = make_pipeline().retrieve("RAG generator model")
    assert hits[0].source == "survey.txt"  # embedding tertipu oleh pengulangan kata


def test_reranker_fixes_ranking_and_fetches_more_candidates():
    rr = KeywordReranker()
    hits = make_pipeline(reranker=rr, candidates=3).retrieve("RAG generator model")
    assert rr.seen == 3  # mengambil 3 kandidat walaupun top_k=1
    assert len(hits) == 1 and hits[0].source == "original.txt"
    assert hits[0].rerank_score == 10.0 and hits[0].score > 0  # skor embedding tetap tersimpan


def test_guardrail_applies_before_rerank():
    rr = KeywordReranker()
    hits = make_pipeline(reranker=rr, min_score=0.99).retrieve("resep rendang")
    assert hits == [] and rr.seen == 0  # tidak ada kandidat lolos -> reranker tidak dipanggil


def test_ask_uses_reranked_context():
    p = make_pipeline(reranker=KeywordReranker())
    res = p.ask("RAG generator model")
    assert res.sources[0].source == "original.txt" and "BART-large" in p.llm.last_prompt


def test_history_appends_rows(tmp_path):
    path = tmp_path / "history.csv"
    append_history(str(path), {"note": "baseline", "hit@k": 0.9, "mrr": 0.6583, "reranker": "off"})
    append_history(str(path), {"note": "rerank", "hit@k": 1.0, "mrr": 0.85, "reranker": "x"})
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    assert [r["note"] for r in rows] == ["baseline", "rerank"]
    assert rows[0]["mrr"] == "0.658" and rows[1]["reranker"] == "x"
