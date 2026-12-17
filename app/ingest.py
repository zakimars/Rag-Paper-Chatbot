"""CLI ingest: python -m app.ingest [--dir data/docs] [--recreate]"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from app.chunking import chunk_file, iter_files
from app.embeddings import Embedder
from app.vectorstore import VectorStore


def ingest_paths(paths: list[Path], embedder: Embedder, store: VectorStore, chunk_size: int, overlap: int) -> dict:
    stats = {"files": 0, "chunks": 0, "skipped": []}
    for path in paths:
        try:
            chunks = chunk_file(path, chunk_size, overlap)
        except Exception as e:  # noqa: BLE001 - laporkan file bermasalah, lanjut ke file lain
            stats["skipped"].append(f"{path.name}: {e}")
            continue
        if not chunks:
            stats["skipped"].append(f"{path.name}: tidak ada teks (PDF hasil scan? perlu OCR)")
            continue
        vectors = embedder.embed_documents([c.text for c in chunks])
        stats["chunks"] += store.upsert(chunks, vectors)
        stats["files"] += 1
        print(f"  ✓ {path.name}: {len(chunks)} chunk")
    return stats


def main() -> None:
    from app.config import settings
    from app.embeddings import get_embedder
    from app.vectorstore import make_client

    parser = argparse.ArgumentParser(description="Ingest dokumen ke vector DB")
    parser.add_argument("--dir", default=settings.docs_dir)
    parser.add_argument("--recreate", action="store_true", help="hapus collection lama dulu")
    args = parser.parse_args()

    files = iter_files(Path(args.dir))
    if not files:
        raise SystemExit(f"Tidak ada file .pdf/.txt/.md di {args.dir}")

    t0 = time.perf_counter()
    embedder = get_embedder()
    store = VectorStore(make_client(settings.qdrant_url, settings.qdrant_path), settings.collection, embedder.dim)
    store.ensure_collection(recreate=args.recreate)
    print(f"Ingest {len(files)} file dari {args.dir} ...")
    stats = ingest_paths(files, embedder, store, settings.chunk_size, settings.chunk_overlap)
    print(f"\nSelesai dalam {time.perf_counter() - t0:.1f}s — {stats['files']} file, {stats['chunks']} chunk.")
    for s in stats["skipped"]:
        print(f"  ⚠ dilewati: {s}")


if __name__ == "__main__":
    main()
