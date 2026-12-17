"""BM25 (pencarian kata kunci) + Reciprocal Rank Fusion untuk hybrid search.

Kenapa perlu?
- Embedding mencari kemiripan MAKNA. Ia lemah untuk istilah persis yang "tidak bermakna" bagi model:
  nama model (BART-large), nama library (FAISS), kode, nama penulis.
- BM25 mencari kecocokan KATA PERSIS, dibobot dengan seberapa langka kata itu di korpus (IDF).
  Kata langka seperti "BART" atau "FAISS" mendapat bobot tinggi.
- Hybrid = gabungkan peringkat keduanya. Chunk yang terlewat oleh embedding bisa masuk lewat BM25.

Ditulis tanpa library (tidak pakai rank_bm25) supaya rumusnya terlihat jelas.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace

from app.vectorstore import SearchHit

# Kata umum Indonesia + Inggris yang tidak membantu pencarian.
STOPWORDS = set("""
yang dan di ke dari pada untuk dengan dalam ini itu atau adalah apa apakah bagaimana berapa siapa kapan mengapa
kenapa saja sebagai oleh juga tidak akan bisa dapat ada para paper menurut tentang
the a an of to in on for with by as is are was were be been being this that these those it its and or not
what which who how when why does do did can from at into than such we our their they et al
""".split())

# Sitasi gaya penulis-tahun di dalam QUERY, mis. "Lewis et al. (2020)", "Lewis et al., 2020", "(Karpukhin et al. 2020)".
# Kata-kata ini menunjuk PAPER yang dimaksud, tapi di korpus justru paling sering muncul di paper lain yang
# MENGUTIPNYA (kalimat sitasi, daftar pustaka). Untuk BM25 sitasi ini dibuang dari query.
_CITATION = re.compile(r"\(?\b[A-Z][\w'-]+(?:\s+(?:and|&|dan)\s+[A-Z][\w'-]+)?\s+et\s+al\.?,?\s*\(?\d{4}[a-z]?\)?\)?")


def strip_citations(query: str) -> str:
    return re.sub(r"\s+", " ", _CITATION.sub(" ", query)).strip()

_TOKEN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Huruf kecil, ambil kata/angka (mempertahankan 'bart-large', 'gpt-3.5'), buang stopword dan 1 huruf."""
    tokens = []
    for tok in _TOKEN.findall(text.lower()):
        if len(tok) < 2 or tok in STOPWORDS:
            continue
        tokens.append(tok)
        if "-" in tok:  # 'bart-large' juga dicocokkan sebagai 'bart' dan 'large'
            tokens.extend(p for p in tok.split("-") if len(p) >= 2 and p not in STOPWORDS)
    return tokens


@dataclass
class _Doc:
    text: str
    source: str
    page: int
    length: int
    doc_header: str = ""


class BM25Index:
    """Okapi BM25 dengan inverted index. k1 mengatur saturasi frekuensi kata, b mengatur normalisasi panjang."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs: list[_Doc] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)  # kata -> [(doc_id, frekuensi)]
        self.idf: dict[str, float] = {}
        self.avg_len = 0.0

    def build(self, chunks: list[dict]) -> "BM25Index":
        """chunks: list dict dengan kunci text, source, page."""
        self.docs.clear()
        self.postings.clear()
        for doc_id, c in enumerate(chunks):
            tokens = tokenize(c["text"])
            self.docs.append(_Doc(c["text"], c["source"], c["page"], len(tokens), c.get("doc_header", "")))
            for term, tf in Counter(tokens).items():
                self.postings[term].append((doc_id, tf))
        n = len(self.docs)
        self.avg_len = (sum(d.length for d in self.docs) / n) if n else 0.0
        # IDF versi BM25 (selalu positif): kata yang muncul di sedikit dokumen -> bobot tinggi
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}
        return self

    def __len__(self) -> int:
        return len(self.docs)

    def search(self, query: str, top_k: int = 20, source: str | None = None) -> list[SearchHit]:
        if not self.docs:
            return []
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(strip_citations(query))):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for doc_id, tf in self.postings[term]:
                d = self.docs[doc_id]
                if source and d.source != source:
                    continue
                norm = self.k1 * (1 - self.b + self.b * d.length / (self.avg_len or 1))
                scores[doc_id] += idf * tf * (self.k1 + 1) / (tf + norm)
        best = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [
            SearchHit(text=self.docs[i].text, source=self.docs[i].source, page=self.docs[i].page,
                      score=0.0, bm25_score=round(s, 4), doc_header=self.docs[i].doc_header)
            for i, s in best
        ]


def hit_key(h: SearchHit) -> tuple:
    return (h.source, h.page, h.text)


def rrf_fuse(rankings: list[list[SearchHit]], k: int = 60, limit: int | None = None) -> list[SearchHit]:
    """Reciprocal Rank Fusion: skor = sum(1 / (k + peringkat)) di setiap daftar.

    Hanya memakai PERINGKAT, bukan skor mentah, sehingga skor cosine (0-1) dan skor BM25 (0-30+)
    yang skalanya berbeda tidak perlu dinormalisasi. k=60 adalah nilai standar dari paper aslinya.
    Info skor dari tiap daftar (score embedding, bm25_score) digabung ke satu hit.
    """
    fused: dict[tuple, float] = defaultdict(float)
    merged: dict[tuple, SearchHit] = {}
    for ranking in rankings:
        for rank, h in enumerate(ranking, 1):
            key = hit_key(h)
            fused[key] += 1.0 / (k + rank)
            if key not in merged:
                merged[key] = h
            else:
                prev = merged[key]
                merged[key] = replace(
                    prev,
                    score=max(prev.score, h.score),
                    bm25_score=prev.bm25_score if prev.bm25_score is not None else h.bm25_score,
                )
    order = sorted(fused, key=fused.get, reverse=True)
    out = [replace(merged[key], fused_score=round(fused[key], 6)) for key in order]
    return out[:limit] if limit else out
