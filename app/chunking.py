"""Memuat dokumen (PDF/TXT/MD) dan memecahnya menjadi chunk dengan metadata sumber + halaman.

Sengaja ditulis tanpa LangChain supaya logikanya terlihat jelas (bagus untuk portfolio & interview).
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Chunk:
    text: str
    source: str  # nama file
    page: int  # nomor halaman (1-based); 1 untuk file teks
    chunk_index: int
    metadata: dict = field(default_factory=dict)
    doc_header: str = ""  # awal halaman pertama (judul + penulis) -> agar LLM tahu chunk ini dari paper apa

    @property
    def id(self) -> str:
        """ID deterministik -> ingest ulang file yang sama tidak membuat duplikat."""
        raw = f"{self.source}|{self.page}|{self.chunk_index}|{self.text}"
        return hashlib.md5(raw.encode("utf-8")).hexdigest()


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"-\n(\w)", r"\1", text)  # gabungkan kata yang terpotong tanda hubung di akhir baris
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    """Recursive splitter: coba potong di paragraf, lalu kalimat, lalu spasi.

    chunk_size & overlap dalam satuan karakter.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap harus lebih kecil dari chunk_size")
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            window = text[start:end]
            # cari titik potong terbaik di paruh kedua window
            for sep in ("\n\n", "\n", ". ", "? ", "! ", "; ", " "):
                cut = window.rfind(sep, chunk_size // 2)
                if cut != -1:
                    end = start + cut + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        next_start = end - overlap
        # mulai chunk berikutnya di awal kata, bukan di tengah kata
        space = text.find(" ", next_start, end)
        start = space + 1 if space != -1 else next_start
        if start <= (end - chunk_size):  # pengaman agar selalu maju
            start = end
    return chunks


def load_pages(path: Path) -> list[tuple[int, str]]:
    """Kembalikan list (nomor_halaman, teks)."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return [(i + 1, clean_text(p.extract_text() or "")) for i, p in enumerate(reader.pages)]
    if suffix in {".txt", ".md"}:
        return [(1, clean_text(path.read_text(encoding="utf-8", errors="ignore")))]
    raise ValueError(f"Format belum didukung: {path.name}")


# Pola khas daftar pustaka. Sitasi di dalam kalimat ("GTE [27], we ...", "(Lewis et al., 2020)")
# sengaja TIDAK cocok, supaya paragraf isi yang banyak sitasinya tidak ikut terbuang.
_REF_PATTERN = re.compile(
    r"\[\d{1,3}\]\s+(?:[A-Z][\w-]*\.?\s|“|\")"  # awal entri: [12] A. Author / [12] “Judul
    r"|arXiv:\s?\d|doi\.org/|https?://|\[Online\]|Available:"
    r"|\bProceedings of\b|\bIn Advances in\b|\bConference on\b|\bJournal of\b|\bVol\.\s?\d"
    r"|,\s(?:19|20)\d{2}[a-z]?\.(?:\s|$)|\bet al\.,? (?:19|20)\d{2}\."
)


def is_reference_chunk(text: str, min_hits: int = 3, min_density: float = 4.0) -> bool:
    """True jika chunk kemungkinan besar berisi daftar pustaka (referensi), bukan isi paper.

    density = jumlah pola referensi per 100 kata. Isi paper biasanya ~0, daftar pustaka 9-40.
    """
    words = len(text.split())
    if words == 0:
        return False
    hits = len(_REF_PATTERN.findall(text))
    return hits >= min_hits and hits / words * 100 >= min_density


def doc_header(first_page_text: str, max_chars: int = 160) -> str:
    """Ambil awal halaman pertama (biasanya judul + nama penulis), buang cap arXiv, rapikan spasi.
    Sengaja tidak mem-parsing judul secara presisi: format tiap paper berbeda, dan LLM cukup paham teks mentah ini."""
    lines = [ln.strip() for ln in first_page_text.splitlines() if ln.strip() and "arxiv:" not in ln.lower()]
    text = re.sub(r"\s+", " ", " ".join(lines)).strip()
    return text[:max_chars].rsplit(" ", 1)[0] + "…" if len(text) > max_chars else text


def chunk_file(path: Path, chunk_size: int = 900, overlap: int = 150, skip_references: bool = True) -> list[Chunk]:
    chunks: list[Chunk] = []
    pages = load_pages(path)
    header = doc_header(pages[0][1]) if pages else ""
    for page_no, text in pages:
        for i, piece in enumerate(split_text(text, chunk_size, overlap)):
            if skip_references and is_reference_chunk(piece):
                continue
            chunks.append(Chunk(text=piece, source=path.name, page=page_no, chunk_index=i, doc_header=header))
    return chunks


SUPPORTED = {".pdf", ".txt", ".md"}


def iter_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in SUPPORTED)
