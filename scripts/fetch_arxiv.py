"""Unduh banyak paper PDF dari arXiv sekaligus ke data/docs/.

Contoh:
  python scripts/fetch_arxiv.py "retrieval augmented generation" --max 30
  python scripts/fetch_arxiv.py --ids-file scripts/papers.txt      # unduh daftar paper tertentu (dipakai demo)
  python scripts/fetch_arxiv.py "large language model agents" --max 20 --out data/docs/agents

Sesuai aturan arXiv, script menunggu 3 detik di antara setiap request.
"""
from __future__ import annotations

import argparse
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

API = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom"}
HEADERS = {"User-Agent": "rag-chatbot-portfolio/0.1 (educational project)"}
DELAY = 3.0


def search(query: str, max_results: int) -> list[dict]:
    params = {
        "search_query": f'all:"{query}"',
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
    }
    r = requests.get(API, params=params, headers=HEADERS, timeout=60)
    r.raise_for_status()
    return parse_feed(r.text)


def fetch_by_ids(ids: list[str]) -> list[dict]:
    """Ambil metadata paper berdasarkan ID arXiv, mis. ["2005.11401", "2305.06983v2"] (versi boleh ditulis)."""
    r = requests.get(API, params={"id_list": ",".join(ids), "max_results": len(ids)}, headers=HEADERS, timeout=60)
    r.raise_for_status()
    return parse_feed(r.text)


def read_ids(path: str) -> list[str]:
    """Satu ID per baris; baris kosong dan komentar (#) diabaikan."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [ln.split("#", 1)[0].strip() for ln in lines if ln.split("#", 1)[0].strip()]


def parse_feed(xml_text: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    papers = []
    for e in root.findall("a:entry", NS):
        arxiv_id = e.findtext("a:id", "", NS).rsplit("/abs/", 1)[-1]
        title = " ".join(e.findtext("a:title", "", NS).split())
        pdf = next((l.get("href") for l in e.findall("a:link", NS) if l.get("title") == "pdf"), None)
        if not pdf and arxiv_id:
            pdf = f"https://arxiv.org/pdf/{arxiv_id}"
        papers.append({"id": arxiv_id, "title": title, "pdf": pdf})
    return papers


def safe_name(arxiv_id: str, title: str) -> str:
    slug = re.sub(r"[^\w\s-]", "", title).strip().lower()
    slug = re.sub(r"[\s_-]+", "-", slug)[:60].strip("-")
    return f"{arxiv_id.replace('/', '_')}_{slug}.pdf"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("query", nargs="?", help='topik, contoh: "retrieval augmented generation"')
    p.add_argument("--ids-file", help="file berisi daftar ID arXiv (satu per baris)")
    p.add_argument("--max", type=int, default=20, help="jumlah paper (default 20)")
    p.add_argument("--out", default="data/docs")
    p.add_argument("--strict", action="store_true", help="keluar dengan error jika ada paper yang gagal diunduh")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.ids_file:
        papers = fetch_by_ids(read_ids(args.ids_file))
        label = args.ids_file
    elif args.query:
        papers = search(args.query, args.max)
        label = args.query
    else:
        p.error("isi topik pencarian atau --ids-file")
    print(f"Ditemukan {len(papers)} paper untuk '{label}'")

    ok = failed = 0
    for i, paper in enumerate(papers, 1):
        dest = out / safe_name(paper["id"], paper["title"])
        if dest.exists():
            print(f"[{i}/{len(papers)}] sudah ada: {dest.name}")
            continue
        time.sleep(DELAY)
        try:
            r = requests.get(paper["pdf"], headers=HEADERS, timeout=120)
            r.raise_for_status()
            if not r.content.startswith(b"%PDF"):
                raise ValueError("respons bukan PDF")
            dest.write_bytes(r.content)
            ok += 1
            print(f"[{i}/{len(papers)}] ✓ {paper['title'][:70]}")
        except Exception as e:  # noqa: BLE001
            print(f"[{i}/{len(papers)}] ✗ gagal {paper['id']}: {e}")
            failed += 1
    print(f"\nSelesai: {ok} PDF baru di {out}/" + (f", {failed} gagal" if failed else ""))
    if args.strict and (failed or not papers):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
