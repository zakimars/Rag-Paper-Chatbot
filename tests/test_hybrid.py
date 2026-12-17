"""Test BM25, Reciprocal Rank Fusion, dan hybrid retrieval (tanpa model asli)."""
import csv

import pytest

from app.bm25 import BM25Index, rrf_fuse, tokenize
from app.chunking import Chunk
from app.rag import RAGPipeline
from app.vectorstore import SearchHit, VectorStore, make_client
from eval.run_eval import HISTORY_FIELDS, append_history
from tests.test_rag import FakeLLM

# Skenario kegagalan nyata: paper yang MENGUTIP Lewis et al. lebih mirip secara makna dengan pertanyaan,
# sedangkan chunk jawaban asli ("BART-large") tidak masuk kandidat embedding.
DOCS = {
    "survey_a.txt": "Lewis et al. 2020 proposed retrieval augmented generation, a popular RAG framework.",
    "survey_b.txt": "Following Lewis et al. 2020, many RAG systems combine a retriever and a generator.",
    "survey_c.txt": "RAG by Lewis et al. 2020 is widely cited in surveys of retrieval augmented models.",
    "lewis_p3.txt": "Generator: BART. We use BART-large, a pre-trained seq2seq transformer with 400M parameters.",
}


class SurveyBiasedEmbedder:
    """Embedding palsu yang 'tertipu': dokumen yang menyebut 'Lewis et al.' dianggap paling mirip."""

    dim = 2

    def _vec(self, text):
        return [1.0, 0.0] if "lewis" in text.lower() else [0.0, 1.0]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return [0.9, 0.1] if "lewis" in text.lower() else [0.5, 0.5]


def make_pipeline(mode="dense", candidates=3, min_score=0.0, top_k=3):
    emb = SurveyBiasedEmbedder()
    store = VectorStore(make_client(path=":memory:"), "t", emb.dim)
    store.ensure_collection()
    for name, text in DOCS.items():
        store.upsert([Chunk(text, name, 1, 0)], emb.embed_documents([text]))
    return RAGPipeline(emb, store, FakeLLM(), top_k=top_k, min_score=min_score,
                       rerank_candidates=candidates, retrieval_mode=mode)


QUESTION = "Model generator apa yang dipakai pada paper RAG Lewis et al. (2020)? BART?"


# ---------- tokenisasi & BM25 ----------
def test_tokenize_keeps_model_names_and_drops_stopwords():
    toks = tokenize("Apa model generator yang dipakai? BART-large dengan 400M parameter")
    assert "bart-large" in toks and "bart" in toks and "large" in toks and "400m" in toks
    assert "apa" not in toks and "yang" not in toks and "dengan" not in toks


def test_bm25_ranks_rare_exact_term_first():
    idx = BM25Index().build([{"text": t, "source": n, "page": 1} for n, t in DOCS.items()])
    hits = idx.search("BART generator", top_k=2)
    assert hits[0].source == "lewis_p3.txt" and hits[0].bm25_score > 0


def test_bm25_source_filter_and_empty_index():
    idx = BM25Index().build([{"text": t, "source": n, "page": 1} for n, t in DOCS.items()])
    assert {h.source for h in idx.search("Lewis RAG", source="survey_b.txt")} == {"survey_b.txt"}
    assert BM25Index().build([]).search("apa saja") == []


def test_bm25_idf_prefers_rare_terms():
    idx = BM25Index().build([{"text": t, "source": n, "page": 1} for n, t in DOCS.items()])
    assert idx.idf["bart"] > idx.idf["lewis"]  # 'lewis' ada di 3 dokumen, 'bart' hanya di 1


# ---------- RRF ----------
def _h(name, score=0.0, bm25=None):
    return SearchHit(text=name, source=name, page=1, score=score, bm25_score=bm25)


def test_rrf_rewards_agreement_and_merges_scores():
    dense = [_h("a", 0.9), _h("b", 0.8), _h("c", 0.7)]
    keyword = [_h("c", bm25=12.0), _h("d", bm25=9.0)]
    fused = rrf_fuse([dense, keyword])
    assert fused[0].source == "c"  # muncul di kedua daftar -> naik ke atas
    assert fused[0].score == 0.7 and fused[0].bm25_score == 12.0 and fused[0].fused_score > 0
    assert {h.source for h in fused} == {"a", "b", "c", "d"}
    assert len(rrf_fuse([dense, keyword], limit=2)) == 2


# ---------- pipeline ----------
def test_dense_only_misses_answer_chunk():
    hits = make_pipeline("dense").retrieve(QUESTION)
    assert "lewis_p3.txt" not in {h.source for h in hits}  # sama seperti kegagalan di eval


def test_hybrid_recovers_answer_chunk_via_bm25():
    p = make_pipeline("hybrid")
    assert len(p.bm25) == 4  # indeks dibangun otomatis dari vector DB
    hits = p.retrieve(QUESTION)
    found = [h for h in hits if h.source == "lewis_p3.txt"]
    assert found and found[0].bm25_score > 0 and found[0].fused_score is not None


def test_hybrid_guardrail_still_uses_dense_score():
    p = make_pipeline("hybrid", min_score=0.99)
    assert p.retrieve("resep rendang BART") == []  # BM25 cocok 'BART', tapi embedding menolak -> di luar topik


def test_hybrid_then_rerank_order():
    class PreferBart:
        name = "fake"

        def __init__(self):
            self.seen = []

        def rerank(self, question, hits):
            self.seen = [h.source for h in hits]
            return sorted(hits, key=lambda h: "BART" not in h.text)

    rr = PreferBart()
    p = make_pipeline("hybrid", top_k=1)
    p.reranker = rr
    hits = p.retrieve(QUESTION)
    assert "lewis_p3.txt" in rr.seen  # re-ranker sekarang menerima kandidat dari BM25
    assert hits[0].source == "lewis_p3.txt"


def test_invalid_mode_rejected():
    with pytest.raises(ValueError):
        make_pipeline("sparse")


def test_refresh_after_new_chunks():
    p = make_pipeline("hybrid")
    text = "FAISS with HNSW is used for MIPS."
    p.store.upsert([Chunk(text, "lewis_p4.txt", 4, 0)], p.embedder.embed_documents([text]))
    assert not p.bm25.search("FAISS")
    p.refresh_bm25()
    assert p.bm25.search("FAISS")[0].source == "lewis_p4.txt"


def test_api_health_reports_mode():
    from fastapi.testclient import TestClient

    from app import api

    p = make_pipeline("hybrid")
    api.app.dependency_overrides[api.get_pipeline] = lambda: p
    try:
        body = TestClient(api.app).get("/health").json()
        assert body["retrieval_mode"] == "hybrid" and body["bm25_chunks"] == 4
        r = TestClient(api.app).post("/ingest", files=[("files", ("new.txt", b"HNSW graph index for FAISS."))])
        assert r.status_code == 200 and TestClient(api.app).get("/health").json()["bm25_chunks"] == 5
    finally:
        api.app.dependency_overrides.clear()


# ---------- history ----------
def test_history_migrates_old_header(tmp_path):
    path = tmp_path / "history.csv"
    old_fields = [f for f in HISTORY_FIELDS if f != "retrieval"]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=old_fields)
        w.writeheader()
        w.writerow({"note": "baseline", "mrr": "0.428"})
    append_history(str(path), {"note": "hybrid", "mrr": 0.6, "retrieval": "hybrid"})
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    assert [r["retrieval"] for r in rows] == ["dense", "hybrid"]
    assert rows[0]["mrr"] == "0.428" and rows[1]["note"] == "hybrid"


# ---------- pembersihan sitasi ----------
@pytest.mark.parametrize("query,expected", [
    ("Model generator apa yang dipakai pada paper RAG Lewis et al. (2020)?", "Model generator apa yang dipakai pada paper RAG ?"),
    ("As shown by (Karpukhin et al., 2020) DPR works", "As shown by DPR works"),
    ("TREC 2025 overview", "TREC 2025 overview"),
    ("What is BART-large?", "What is BART-large?"),
])
def test_strip_citations(query, expected):
    from app.bm25 import strip_citations

    assert strip_citations(query) == expected


def test_citation_in_query_no_longer_favours_citing_papers():
    chunks = [
        {"text": "As in Lewis et al. 2020 and Lewis et al. 2021, we build on RAG [12].", "source": "citing.pdf", "page": 9},
        {"text": "Generator: BART. We use BART-large as the generator model.", "source": "original.pdf", "page": 3},
        {"text": "Another unrelated passage about graphs.", "source": "other.pdf", "page": 1},
    ]
    hits = BM25Index().build(chunks).search("Model generator apa yang dipakai pada paper RAG Lewis et al. (2020)?")
    assert hits[0].source == "original.pdf"


# ---------- evaluasi tingkat chunk & header dokumen ----------
def test_evidence_level_match():
    from eval.run_eval import is_match, match_level

    hit = SearchHit(text="We use\nBART-large [32], a pre-trained seq2seq", source="2005.11401v4.pdf", page=3, score=0.8)
    other = SearchHit(text="RAG-Sequence uses the same document", source="2005.11401v4.pdf", page=3, score=0.8)
    item = {"source": "2005.11401.pdf", "page": 3, "evidence": "BART-large"}
    assert is_match(hit, item) and not is_match(other, item)  # halaman sama, tapi chunk tanpa bukti ditolak
    assert is_match(hit, {"source": "2005.11401.pdf", "page": 3, "evidence": "we use bart-large"})  # spasi/huruf
    assert match_level([item]) == "chunk" and match_level([{"source": "a", "page": 1}]) == "page"


def test_doc_header_skips_arxiv_stamp_and_truncates():
    from app.chunking import doc_header

    page1 = "arXiv:2502.00306v2  [cs.CR]  30 Jun 2025\nRiddle Me This! Stealthy Membership\nInference for RAG\nAli Naseh"
    assert doc_header(page1) == "Riddle Me This! Stealthy Membership Inference for RAG Ali Naseh"
    long = "Title " + "word " * 100
    out = doc_header(long, max_chars=50)
    assert len(out) <= 51 and out.endswith("…")


def test_chunk_file_and_prompt_carry_doc_header(tmp_path):
    from app.chunking import chunk_file
    from app.rag import build_prompt

    f = tmp_path / "paper.txt"
    f.write_text("Retrieval-Augmented Generation\nPatrick Lewis\n\nWe use BART-large as generator.", encoding="utf-8")
    chunks = chunk_file(f)
    assert chunks[0].doc_header.startswith("Retrieval-Augmented Generation Patrick Lewis")
    hit = SearchHit(text=chunks[0].text, source="paper.txt", page=1, score=0.9, doc_header=chunks[0].doc_header)
    assert "dokumen: Retrieval-Augmented Generation Patrick Lewis" in build_prompt("generator?", [hit])
    plain = SearchHit(text="x", source="old.txt", page=1, score=0.9)  # data lama tanpa header
    assert "[1] (sumber: old.txt, hal. 1)\n" in build_prompt("q", [plain])


def test_doc_header_survives_vector_db_and_bm25():
    store = VectorStore(make_client(path=":memory:"), "h", 2)
    store.ensure_collection()
    store.upsert([Chunk("BART-large generator", "p.pdf", 3, 0, doc_header="RAG paper by Lewis")], [[1.0, 0.0]])
    assert store.search([1.0, 0.0], top_k=1)[0].doc_header == "RAG paper by Lewis"
    idx = BM25Index().build(store.iter_chunks())
    assert idx.search("BART")[0].doc_header == "RAG paper by Lewis"


# ---------- ingest bersih (tanpa duplikat) ----------
def _store():
    from tests.test_rag import FakeEmbedder

    emb = FakeEmbedder()
    store = VectorStore(make_client(path=":memory:"), "ing", emb.dim)
    store.ensure_collection()
    return emb, store


def test_reingest_replaces_old_chunks(tmp_path):
    from app.ingest import ingest_paths

    emb, store = _store()
    f = tmp_path / "paper.txt"
    f.write_text("versi lama " * 200, encoding="utf-8")
    ingest_paths([f], emb, store, chunk_size=300, overlap=50)
    f.write_text("versi baru yang jauh lebih pendek", encoding="utf-8")
    ingest_paths([f], emb, store, chunk_size=300, overlap=50)
    texts = [c["text"] for c in store.iter_chunks()]
    assert texts == ["versi baru yang jauh lebih pendek"]  # tidak ada sisa chunk versi lama


def test_prune_removes_renamed_files(tmp_path):
    from app.ingest import ingest_paths, prune_missing

    emb, store = _store()
    old = tmp_path / "2005.11401v4.pdf.txt"
    old.write_text("BART-large generator", encoding="utf-8")
    ingest_paths([old], emb, store, 900, 150)
    new = tmp_path / "2005.11401.pdf.txt"
    old.rename(new)  # file diganti nama, persis seperti kasus nyata
    ingest_paths([new], emb, store, 900, 150)
    assert sorted(store.list_sources()) == ["2005.11401.pdf.txt", "2005.11401v4.pdf.txt"]  # duplikat
    assert prune_missing(store, [new]) == ["2005.11401v4.pdf.txt"]
    assert store.list_sources() == ["2005.11401.pdf.txt"]


def test_api_ingest_does_not_prune_other_files():
    from fastapi.testclient import TestClient

    from app import api

    p = make_pipeline("hybrid")
    api.app.dependency_overrides[api.get_pipeline] = lambda: p
    try:
        TestClient(api.app).post("/ingest", files=[("files", ("extra.txt", b"FAISS HNSW index"))])
        assert set(p.store.list_sources()) == set(DOCS) | {"extra.txt"}
    finally:
        api.app.dependency_overrides.clear()
