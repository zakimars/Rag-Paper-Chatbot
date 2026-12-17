"""Evaluasi RAG — bagian yang paling membedakan project ini dari tutorial biasa.

1. Retrieval: Hit@k dan MRR -> apakah chunk dari file (dan halaman) yang benar ikut terambil?
2. Generation (opsional, --judge): LLM-as-judge menilai faithfulness (jawaban didukung konteks?)
   dan correctness (jawaban sesuai jawaban acuan?), skala 1-5.

Format eval/questions.jsonl (satu JSON per baris; "page" dan "evidence" opsional):
{"question": "...", "source": "file.pdf", "page": 12, "evidence": "frasa persis dari jawaban", "reference": "..."}
{"question": "...", "source": "file.pdf", "page": [5, 6], "reference": "..."}
Dengan "evidence", sebuah chunk baru dihitung benar jika memuat frasa tersebut (level chunk, paling ketat).

Jalankan:
  python -m eval.run_eval --k 5                 # retrieval saja (cepat, tanpa API)
  python -m eval.run_eval --k 5 --judge         # + kualitas jawaban (pakai kuota Gemini)
  python -m eval.run_eval --judge --limit 3     # coba 3 pertanyaan dulu
  python -m eval.run_eval --judge --no-rerank --note "baseline"   # matikan re-ranker untuk pembanding
  python -m eval.run_eval --judge --retrieval hybrid --note "hybrid"  # embedding + BM25

Setiap run otomatis dicatat (config + metrik) ke eval/history.csv -> tabel eksperimen untuk README.
Model penilai bisa dibedakan lewat env JUDGE_MODEL (misalnya gemini-3.5-flash-lite agar lebih cepat).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import time
from datetime import datetime
from pathlib import Path

JUDGE_PROMPT = """Nilai jawaban chatbot berikut. Balas HANYA dengan JSON: {{"faithfulness": n, "correctness": n}}
dengan n bilangan bulat 1-5.
- faithfulness: seberapa jauh jawaban didukung KONTEKS (5 = semua klaim ada di konteks, 1 = banyak karangan).
  Jika chatbot menyatakan informasinya tidak ada dan memang tidak ada di KONTEKS, itu jujur: faithfulness 5.
- correctness: seberapa sesuai jawaban dengan JAWABAN ACUAN (5 = sama maknanya, 1 = salah).

PERTANYAAN: {question}
KONTEKS:
{context}
JAWABAN ACUAN: {reference}
JAWABAN CHATBOT: {answer}"""


def load_questions(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _stem(name: str) -> str:
    return Path(name.strip().lower()).stem


def same_source(actual: str, expected: str) -> bool:
    """Toleran terhadap beda huruf besar/kecil, ekstensi, dan akhiran versi arXiv
    (mis. "2005.11401.pdf" dianggap sama dengan "2005.11401v4.pdf")."""
    a, e = _stem(actual), _stem(expected)
    return a == e or a.startswith(e) or e.startswith(a)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def is_match(hit, item: dict) -> bool:
    """Cocok jika file sama, (bila diisi) halamannya termasuk halaman jawaban, dan (bila diisi) chunk memuat
    frasa "evidence". "page" boleh satu angka (3) atau daftar ([5, 6])."""
    if not same_source(hit.source, item["source"]):
        return False
    page = item.get("page")
    if page is not None and hit.page not in (page if isinstance(page, list) else [page]):
        return False
    evidence = item.get("evidence")
    return evidence is None or _norm(evidence) in _norm(hit.text)


def match_level(items: list[dict]) -> str:
    """Label seberapa ketat pencocokan dipakai di set pertanyaan ini (untuk kolom history)."""
    if all("evidence" in it for it in items):
        return "chunk"
    if all("page" in it for it in items):
        return "page"
    return "file"


def check_sources(items: list[dict], available: list[str]) -> list[str]:
    """Kembalikan nama source di questions.jsonl yang tidak ditemukan di database."""
    missing = {it["source"] for it in items if not any(same_source(a, it["source"]) for a in available)}
    return sorted(missing)


def _via(h) -> str:
    """Penanda asal kandidat pada mode hybrid: [D]=embedding, [B]=BM25, [D+B]=keduanya."""
    bm25 = getattr(h, "bm25_score", None) is not None
    dense = getattr(h, "score", 0) > 0
    if getattr(h, "fused_score", None) is None:
        return ""
    return " [D+B]" if (bm25 and dense) else (" [B]" if bm25 else " [D]")


def retrieval_metrics(rag, items: list[dict], k: int) -> tuple[dict, list[dict]]:
    rows, rr, times = [], [], []
    for item in items:
        t0 = time.perf_counter()
        hits = rag.retrieve(item["question"], top_k=k)
        times.append((time.perf_counter() - t0) * 1000)
        rank = next((i for i, h in enumerate(hits, 1) if is_match(h, item)), None)
        rr.append(1 / rank if rank else 0.0)
        rows.append({
            "question": item["question"],
            "expected_source": item["source"],
            "rank": rank or "",
            "top_score": round(hits[0].score, 4) if hits else "",
            "retrieved": " | ".join(f"{h.source} p{h.page}{_via(h)}" for h in hits),
        })
    summary = {"hit@k": sum(1 for r in rr if r > 0) / len(rr), "mrr": statistics.mean(rr),
               "avg_retrieval_ms": round(statistics.mean(times))}
    return summary, rows


def parse_judge(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}


def judge(rag, judge_llm, items: list[dict], rows: list[dict], max_consecutive_failures: int = 3) -> dict:
    from app.llm import QuotaExhausted

    faith, corr = [], []
    failures = 0
    for i, (item, row) in enumerate(zip(items, rows), 1):
        if failures >= max_consecutive_failures:
            row.update(error="dilewati: terlalu banyak kegagalan berturut-turut")
            continue
        t0 = time.perf_counter()
        try:
            res = rag.ask(item["question"])
            ctx = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(res.contexts, 1)) or "(kosong)"
            scores = parse_judge(judge_llm.generate("Kamu adalah evaluator yang ketat dan objektif.", JUDGE_PROMPT.format(
                question=item["question"], context=ctx, reference=item.get("reference", "-"), answer=res.answer)))
            row.update(answer=res.answer, latency_ms=res.latency_ms, **scores)
            if "faithfulness" in scores:
                faith.append(scores["faithfulness"])
                corr.append(scores["correctness"])
            status = f"F={scores.get('faithfulness', '?')} C={scores.get('correctness', '?')}"
            failures = 0
        except QuotaExhausted as e:
            row.update(error="kuota harian habis")
            print(f"  [{i}/{len(items)}] BERHENTI: {e}")
            failures = max_consecutive_failures  # sisa pertanyaan dilewati
            continue
        except Exception as e:  # noqa: BLE001 - satu pertanyaan gagal tidak boleh menghentikan semuanya
            row.update(error=str(e)[:200])
            status = f"GAGAL ({str(e)[:60]})"
            failures += 1
            if failures >= max_consecutive_failures:
                status += f" -> {failures}x gagal berturut-turut, sisa pertanyaan dilewati"
        print(f"  [{i}/{len(items)}] {status} · {time.perf_counter() - t0:.0f}s · {item['question'][:50]}")
    return {"faithfulness": statistics.mean(faith) if faith else None,
            "correctness": statistics.mean(corr) if corr else None,
            "judged": f"{len(faith)}/{len(items)}"}


HISTORY_FIELDS = ["timestamp", "note", "n_questions", "k", "embedding_model", "chunk_size", "chunk_overlap",
                  "reranker", "rerank_candidates", "llm_model", "judge_model",
                  "hit@k", "mrr", "faithfulness", "correctness", "judged", "avg_retrieval_ms", "retrieval", "match_level"]


def _migrate_history_header(path: str) -> None:
    """File history lama tanpa kolom baru (mis. 'retrieval') ditulis ulang dengan header terbaru.
    Baris lama diberi nilai kosong, kecuali 'retrieval' yang diisi 'dense' (satu-satunya mode saat itu)."""
    p = Path(path)
    if not p.exists():
        return
    with open(p, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        old_fields = reader.fieldnames or []
        rows = list(reader)
    if old_fields == HISTORY_FIELDS:
        return
    for r in rows:
        if "retrieval" not in old_fields:
            r["retrieval"] = "dense"
        if "match_level" not in old_fields:
            r["match_level"] = ""
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HISTORY_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _fallback_path(path: str) -> str:
    p = Path(path)
    return str(p.with_name(f"{p.stem}_{datetime.now():%Y%m%d_%H%M%S}{p.suffix}"))


def _locked_warning(path: str, used: str) -> None:
    print(f"\n⚠ {path} sedang terkunci (kemungkinan terbuka di Excel). Hasil disimpan ke {used}.")
    print("  Tutup file di Excel sebelum menjalankan eval berikutnya.")


def append_history(path: str, record: dict) -> str:
    """Tambahkan satu baris ringkasan eksperimen ke eval/history.csv (dibuat jika belum ada).
    Kembalikan path yang benar-benar ditulis."""
    row = {k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in record.items()}
    try:
        _migrate_history_header(path)
    except PermissionError:
        pass  # file terkunci -> akan ditulis ke file cadangan di bawah
    for target in (path, _fallback_path(path)):
        new_file = not Path(target).exists()
        try:
            with open(target, "a", newline="", encoding="utf-8-sig" if new_file else "utf-8") as f:
                w = csv.DictWriter(f, fieldnames=HISTORY_FIELDS, extrasaction="ignore")
                if new_file:
                    w.writeheader()
                w.writerow(row)
            if target != path:
                _locked_warning(path, target)
            return target
        except PermissionError:
            continue
    raise PermissionError(f"Tidak bisa menulis {path}")


def write_csv(rows: list[dict], path: str) -> str:
    """Tulis detail per pertanyaan. Kalau file terkunci, simpan ke nama lain. Kembalikan path yang ditulis."""
    try:
        _write_rows(rows, path)
        return path
    except PermissionError:
        alt = _fallback_path(path)
        _write_rows(rows, alt)
        _locked_warning(path, alt)
        return alt


def _write_rows(rows: list[dict], path: str) -> None:
    order = ["question", "expected_source", "rank", "top_score", "retrieved",
             "faithfulness", "correctness", "latency_ms", "answer", "error"]
    fields = [f for f in order if any(f in r for r in rows)]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig agar rapi di Excel
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--file", default="eval/questions.jsonl")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--judge", action="store_true", help="aktifkan LLM-as-judge (memakai kuota API)")
    p.add_argument("--limit", type=int, default=0, help="hanya evaluasi N pertanyaan pertama")
    p.add_argument("--out", default="eval/results.csv")
    p.add_argument("--no-rerank", action="store_true", help="matikan re-ranker walaupun aktif di .env")
    p.add_argument("--retrieval", choices=["dense", "hybrid"], help="override RETRIEVAL_MODE di .env")
    p.add_argument("--note", default="", help='label eksperimen untuk history, mis. "baseline"')
    p.add_argument("--history", default="eval/history.csv")
    args = p.parse_args()

    if args.no_rerank:
        os.environ["RERANKER_MODEL"] = ""  # diset sebelum config dibaca -> model re-ranker tidak dimuat
    if args.retrieval:
        os.environ["RETRIEVAL_MODE"] = args.retrieval
    from app.api import get_pipeline
    from app.llm import get_llm

    items = load_questions(Path(args.file))
    if args.limit:
        items = items[: args.limit]

    from app.config import settings

    rag = get_pipeline()
    rag.min_score = 0.0  # evaluasi retrieval murni, tanpa threshold
    if args.no_rerank:
        rag.reranker = None
    reranker_name = rag.reranker.name if rag.reranker else "off"
    judge_model = os.getenv("JUDGE_MODEL") or settings.llm_model
    print(f"Config: retrieval={rag.retrieval_mode} embedding={settings.embedding_model} "
          f"chunk={settings.chunk_size}/{settings.chunk_overlap} k={args.k} reranker={reranker_name} "
          f"llm={settings.llm_model}")

    available = rag.store.list_sources()
    missing = check_sources(items, available)
    if missing:
        print("\n⚠ Nama source berikut di questions.jsonl TIDAK ditemukan di database:")
        for m in missing:
            print(f"   - {m}")
        print("  Contoh nama file yang ada:", ", ".join(available[:5]), "...")
        print("  -> Samakan kolom \"source\" dengan nama file di data/docs/, lalu jalankan lagi.\n")

    print(f"Retrieval: {len(items)} pertanyaan, k={args.k}")
    summary, rows = retrieval_metrics(rag, items, args.k)

    if args.judge:
        judge_llm = get_llm(os.getenv("JUDGE_MODEL")) if os.getenv("JUDGE_MODEL") else rag.llm
        print(f"Judge: menjawab + menilai {len(items)} pertanyaan (bisa beberapa menit)...")
        try:
            summary.update(judge(rag, judge_llm, items, rows))
        except KeyboardInterrupt:
            print("\nDihentikan (Ctrl+C). Hasil yang sudah ada tetap disimpan.")

    for key, v in summary.items():
        label = f"hit@{args.k}" if key == "hit@k" else key
        print(f"  {label:>16}: {v:.3f}" if isinstance(v, float) else f"  {label:>16}: {v}")

    out_path = write_csv(rows, args.out)
    # salinan permanen per run, supaya detail run sebelumnya tidak tertimpa
    slug = re.sub(r"[^a-z0-9]+", "-", (args.note or "run").lower()).strip("-")[:40] or "run"
    archive = Path(args.out).parent / "runs" / f"{datetime.now():%Y%m%d_%H%M}_{slug}.csv"
    archive.parent.mkdir(parents=True, exist_ok=True)
    write_csv(rows, str(archive))
    history_path = append_history(args.history, {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"), "note": args.note, "n_questions": len(items),
        "k": args.k, "embedding_model": settings.embedding_model, "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap, "reranker": reranker_name, "retrieval": rag.retrieval_mode,
        "match_level": match_level(items),
        "rerank_candidates": rag.rerank_candidates if rag.reranker else "",
        "llm_model": settings.llm_model if args.judge else "", "judge_model": judge_model if args.judge else "",
        **summary,
    })
    print(f"\nDetail per pertanyaan -> {out_path} (arsip: {archive})   |   ringkasan -> {history_path}")


if __name__ == "__main__":
    main()
