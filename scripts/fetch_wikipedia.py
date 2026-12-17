"""Unduh banyak artikel Wikipedia (default: Bahasa Indonesia) sebagai file .md ke data/docs/.

Contoh:
  python scripts/fetch_wikipedia.py "makanan khas Indonesia" --max 40
  python scripts/fetch_wikipedia.py "sejarah Indonesia" --max 50 --out data/docs/sejarah
  python scripts/fetch_wikipedia.py "machine learning" --lang en --max 30
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import requests

HEADERS = {"User-Agent": "rag-chatbot-portfolio/0.1 (educational project)"}
MIN_CHARS = 1500  # lewati artikel yang terlalu pendek (stub)


def api(lang: str, **params) -> dict:
    params = {"action": "query", "format": "json", "formatversion": 2, **params}
    r = requests.get(f"https://{lang}.wikipedia.org/w/api.php", params=params, headers=HEADERS, timeout=60)
    r.raise_for_status()
    return r.json()


def search_titles(query: str, lang: str, limit: int) -> list[str]:
    data = api(lang, list="search", srsearch=query, srlimit=min(limit, 50), srnamespace=0)
    return [hit["title"] for hit in data["query"]["search"]]


def fetch_text(title: str, lang: str) -> str:
    data = api(lang, prop="extracts", explaintext=1, exsectionformat="wiki", titles=title, redirects=1)
    pages = data["query"]["pages"]
    return pages[0].get("extract", "") if pages else ""


def to_markdown(title: str, text: str, lang: str) -> str:
    # "== Judul ==" -> "## Judul" agar struktur bagian tetap terbaca
    text = re.sub(r"^(=+)\s*(.*?)\s*\1\s*$", lambda m: "#" * len(m.group(1)) + " " + m.group(2), text, flags=re.M)
    # buang bagian penutup yang tidak berguna untuk RAG
    text = re.split(r"^#+ (Referensi|Lihat pula|Pranala luar|Catatan|References|See also|External links)\s*$",
                    text, maxsplit=1, flags=re.M)[0]
    url = f"https://{lang}.wikipedia.org/wiki/{title.replace(' ', '_')}"
    return f"# {title}\n\nSumber: {url}\n\n{text.strip()}\n"


def safe_name(title: str) -> str:
    return re.sub(r'[\\/:*?"<>|]', "_", title)[:100] + ".md"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("query", help='topik, contoh: "makanan khas Indonesia"')
    p.add_argument("--max", type=int, default=30, help="jumlah artikel (maks 50 per query)")
    p.add_argument("--lang", default="id", help="kode bahasa Wikipedia (id, en, ...)")
    p.add_argument("--out", default="data/docs")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    titles = search_titles(args.query, args.lang, args.max)
    print(f"Ditemukan {len(titles)} artikel untuk '{args.query}'")

    ok = 0
    for i, title in enumerate(titles, 1):
        try:
            text = fetch_text(title, args.lang)
            if len(text) < MIN_CHARS:
                print(f"[{i}/{len(titles)}] - dilewati (terlalu pendek): {title}")
                continue
            (out / safe_name(title)).write_text(to_markdown(title, text, args.lang), encoding="utf-8")
            ok += 1
            print(f"[{i}/{len(titles)}] ✓ {title} ({len(text):,} karakter)")
        except Exception as e:  # noqa: BLE001
            print(f"[{i}/{len(titles)}] ✗ gagal {title}: {e}")
        time.sleep(0.5)
    print(f"\nSelesai: {ok} artikel di {out}/")


if __name__ == "__main__":
    main()
