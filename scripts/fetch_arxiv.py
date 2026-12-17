"""Unduh banyak paper PDF dari arXiv sekaligus ke data/docs/.

Contoh:
  python scripts/fetch_arxiv.py "retrieval augmented generation" --max 30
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
    p.add_argument("query", help='topik, contoh: "retrieval augmented generation"')
    p.add_argument("--max", type=int, default=20, help="jumlah paper (default 20)")
    p.add_argument("--out", default="data/docs")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    papers = search(args.query, args.max)
    print(f"Ditemukan {len(papers)} paper untuk '{args.query}'")

    ok = 0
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
    print(f"\nSelesai: {ok} PDF baru di {out}/")


if __name__ == "__main__":
    main()
