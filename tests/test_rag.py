"""Unit test tanpa internet/API key: embedder & LLM diganti versi palsu (fake)."""
import hashlib
import math
import re

import pytest
from fastapi.testclient import TestClient

from app.chunking import Chunk, chunk_file, split_text
from app.rag import NO_CONTEXT_ANSWER, RAGPipeline, build_prompt
from app.vectorstore import VectorStore, make_client

DIM = 256


class FakeEmbedder:
    """Bag-of-words hashing: cukup untuk menguji bahwa retrieval mengembalikan chunk yang relevan."""

    dim = DIM

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * DIM
        for tok in re.findall(r"\w+", text.lower()):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % DIM] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeLLM:
    def __init__(self):
        self.last_prompt = ""

    def generate(self, system, prompt):
        self.last_prompt = prompt
        return "Jawaban palsu [1]"


DOCS = {
    "gpio.txt": "GPIO port harus diaktifkan clock-nya lewat register RCC AHB1ENR sebelum dipakai.",
    "uart.txt": "UART baud rate dihitung dari clock APB dibagi nilai register BRR.",
    "pwm.txt": "PWM dibangkitkan oleh timer dengan mengatur register ARR dan CCR untuk duty cycle.",
}


@pytest.fixture
def pipeline(tmp_path):
    emb = FakeEmbedder()
    store = VectorStore(make_client(path=":memory:"), "test", emb.dim)
    store.ensure_collection()
    for name, text in DOCS.items():
        chunks = [Chunk(text=text, source=name, page=1, chunk_index=0)]
        store.upsert(chunks, emb.embed_documents([text]))
    return RAGPipeline(emb, store, FakeLLM(), top_k=2, min_score=0.1)


# ---------- chunking ----------
def test_split_short_text_single_chunk():
    assert split_text("halo dunia", 100, 10) == ["halo dunia"]


def test_split_respects_size_and_covers_text():
    text = " ".join(f"Kalimat nomor {i} tentang mikrokontroler." for i in range(200))
    chunks = split_text(text, 300, 50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)
    assert chunks[0].startswith("Kalimat nomor 0") and chunks[-1].endswith("199 tentang mikrokontroler.")


def test_split_invalid_overlap():
    with pytest.raises(ValueError):
        split_text("abc", 100, 100)


def test_chunk_file_txt(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("Paragraf satu.\n\nParagraf dua.", encoding="utf-8")
    chunks = chunk_file(f)
    assert chunks[0].source == "a.txt" and chunks[0].page == 1
    assert chunks[0].id == chunk_file(f)[0].id  # ID deterministik


REFERENCE_TEXTS = [
    "Vol. 16, No. 2, 2025 [10] Y. B. I. Radi, Al-Bitaqat: Chapters of the Noble Quran. Dakwah Corner, 2023. "
    "[11] C. Njeh, H. Nakouri, and F. Jaafar, “Enhancing rag-retrieval to improve answers",
    "[182] “What is RLHF?” AWS, 2024. [Online]. Available: https://aws.amazon.com/what-is/rlhf/ "
    "[183] “RLHF for RAG,” arXiv:2312.14925, 2023. [Online].",
    "Lewis, P., Perez, E., et al. 2020. Retrieval-augmented generation. In Advances in Neural Information "
    "Processing Systems. Karpukhin, V., Oguz, B., et al. 2020. Dense passage retrieval. In Proceedings of EMNLP.",
]
CONTENT_TEXTS = [
    "Impact of Retriever. Apart from GTE [27], we also experiment with BGE [27] as a retriever. Table 3 compares "
    "the retrieval rates for both retrievers across various attacks, with or without query rewriting.",
    "Dense retrievers such as DPR (Karpukhin et al., 2020) and Contriever (Izacard et al., 2022) outperform BM25 "
    "(Robertson et al., 2009) on most benchmarks [3, 7, 12]. Later work [15] combined both signals.",
    "Rendang adalah masakan daging bercita rasa pedas yang dimasak berulang-ulang dengan santan sampai kering.",
]


@pytest.mark.parametrize("text", REFERENCE_TEXTS)
def test_reference_chunks_detected(text):
    from app.chunking import is_reference_chunk

    assert is_reference_chunk(text)


@pytest.mark.parametrize("text", CONTENT_TEXTS)
def test_content_chunks_kept(text):
    from app.chunking import is_reference_chunk

    assert not is_reference_chunk(text)


def test_chunk_file_skips_references(tmp_path):
    f = tmp_path / "paper.txt"
    f.write_text(CONTENT_TEXTS[0] + "\n\n" + "\n\n".join(REFERENCE_TEXTS * 5), encoding="utf-8")
    kept = chunk_file(f, chunk_size=300, overlap=50)
    assert kept and all("Impact of Retriever" in c.text or "[" not in c.text[:5] for c in kept)
    assert len(kept) < len(chunk_file(f, chunk_size=300, overlap=50, skip_references=False))


# ---------- retrieval & RAG ----------
def test_upsert_is_idempotent(pipeline):
    before = pipeline.store.count()
    text = DOCS["gpio.txt"]
    pipeline.store.upsert([Chunk(text, "gpio.txt", 1, 0)], pipeline.embedder.embed_documents([text]))
    assert pipeline.store.count() == before == 3


def test_retrieve_relevant_first(pipeline):
    hits = pipeline.retrieve("bagaimana menghitung baud rate UART")
    assert hits[0].source == "uart.txt"


def test_source_filter(pipeline):
    hits = pipeline.retrieve("register", source="pwm.txt")
    assert {h.source for h in hits} == {"pwm.txt"}


def test_ask_returns_citations(pipeline):
    res = pipeline.ask("register apa untuk clock GPIO?")
    assert res.answer == "Jawaban palsu [1]"
    assert res.sources[0].source == "gpio.txt" and res.sources[0].n == 1
    assert "[1] (sumber: gpio.txt, hal. 1)" in pipeline.llm.last_prompt


def test_no_context_guardrail(pipeline):
    pipeline.min_score = 0.99
    res = pipeline.ask("resep rendang padang")
    assert res.answer == NO_CONTEXT_ANSWER and res.sources == []
    assert pipeline.llm.last_prompt == ""  # LLM tidak dipanggil


def test_history_in_prompt(pipeline):
    hits = pipeline.retrieve("PWM duty cycle")
    prompt = build_prompt("lalu ARR?", hits, [{"role": "user", "content": "apa itu PWM"}])
    assert "Pengguna: apa itu PWM" in prompt


# ---------- API ----------
def test_api_endpoints(pipeline):
    from app import api

    api.app.dependency_overrides[api.get_pipeline] = lambda: pipeline
    client = TestClient(api.app)
    assert client.get("/health").json()["chunks"] == 3
    assert client.get("/sources").json()["sources"] == sorted(DOCS)
    r = client.post("/ask", json={"question": "baud rate UART", "history": []})
    assert r.status_code == 200 and r.json()["sources"][0]["source"] == "uart.txt"
    r = client.post("/ingest", files=[("files", ("adc.txt", b"ADC mengubah sinyal analog menjadi digital."))])
    assert r.json()["files"] == 1 and client.get("/health").json()["chunks"] == 4
    assert client.post("/ingest", files=[("files", ("x.exe", b"0"))]).status_code == 400
    assert client.post("/ask", json={"question": "a"}).status_code == 422
    api.app.dependency_overrides.clear()
