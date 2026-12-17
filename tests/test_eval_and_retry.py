"""Test untuk eval (pencocokan nama file, ketahanan saat LLM error) dan retry Gemini."""
import pytest

from app.chunking import Chunk
from app.llm import with_retry
from app.rag import RAGPipeline
from app.vectorstore import VectorStore, make_client
from eval.run_eval import check_sources, judge, retrieval_metrics, same_source
from tests.test_rag import DOCS, FakeEmbedder, FakeLLM


class ApiErr(Exception):
    def __init__(self, code):
        super().__init__(f"{code} error")
        self.code = code


@pytest.mark.parametrize("actual,expected", [
    ("2005.11401v4.pdf", "2005.11401.pdf"),
    ("2005.11401.pdf", "2005.11401v4.pdf"),
    ("Rendang.md", "rendang.md"),
    ("2005.11401v4_retrieval-augmented-generation.pdf", "2005.11401v4.pdf"),
])
def test_same_source_tolerant(actual, expected):
    assert same_source(actual, expected)


def test_same_source_rejects_other_file():
    assert not same_source("2406.13249v2.pdf", "2005.11401.pdf")


def test_check_sources_reports_missing():
    items = [{"source": "2005.11401.pdf"}, {"source": "tidak_ada.pdf"}]
    assert check_sources(items, ["2005.11401v4.pdf", "lain.pdf"]) == ["tidak_ada.pdf"]


def test_retry_recovers_from_503():
    calls, waits = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ApiErr(503)
        return "ok"

    assert with_retry(flaky, max_retries=4, backoff_seconds=10, sleep=waits.append) == "ok"
    assert waits == [10, 20]


def test_retry_gives_up_and_does_not_retry_client_errors():
    with pytest.raises(ApiErr):
        with_retry(lambda: (_ for _ in ()).throw(ApiErr(503)), max_retries=2, sleep=lambda s: None)
    calls = []

    def bad_request():
        calls.append(1)
        raise ApiErr(400)

    with pytest.raises(ApiErr):
        with_retry(bad_request, sleep=lambda s: None)
    assert len(calls) == 1  # error 400 (salah request) tidak diulang


@pytest.fixture
def rag():
    emb = FakeEmbedder()
    store = VectorStore(make_client(path=":memory:"), "t", emb.dim)
    store.ensure_collection()
    for name, text in DOCS.items():
        store.upsert([Chunk(text, name.replace(".txt", "v2.txt"), 1, 0)], emb.embed_documents([text]))
    return RAGPipeline(emb, store, FakeLLM(), top_k=3)


def test_retrieval_metrics_with_version_suffix(rag):
    items = [{"question": "baud rate UART", "source": "uart.txt"},
             {"question": "duty cycle PWM timer", "source": "pwm.txt"}]
    summary, rows = retrieval_metrics(rag, items, 3)
    assert summary["hit@k"] == 1.0 and summary["mrr"] == 1.0
    assert "uartv2.txt p1" in rows[0]["retrieved"]


def test_judge_continues_after_error(rag):
    class FlakyJudge:
        n = 0

        def generate(self, system, prompt):
            self.n += 1
            if self.n == 1:
                raise ApiErr(503)
            return '{"faithfulness": 5, "correctness": 4}'

    items = [{"question": "baud rate UART", "source": "uart.txt", "reference": "x"},
             {"question": "duty cycle PWM", "source": "pwm.txt", "reference": "y"}]
    _, rows = retrieval_metrics(rag, items, 3)
    summary = judge(rag, FlakyJudge(), items, rows)
    assert "error" in rows[0] and rows[1]["faithfulness"] == 5
    assert summary["judged"] == "1/2" and summary["faithfulness"] == 5


def test_judge_sees_full_context_not_snippet(rag):
    long_text = "awal " + "isi " * 200 + "FAKTA_DI_AKHIR_CHUNK"
    emb = rag.embedder
    rag.store.upsert([Chunk(long_text, "panjang.txt", 1, 0)], emb.embed_documents([long_text]))

    class SpyJudge:
        prompt = ""

        def generate(self, system, prompt):
            self.prompt = prompt
            return '{"faithfulness": 5, "correctness": 5}'

    spy = SpyJudge()
    items = [{"question": "awal isi fakta", "source": "panjang.txt", "reference": "x"}]
    _, rows = retrieval_metrics(rag, items, 3)
    judge(rag, spy, items, rows)
    assert "FAKTA_DI_AKHIR_CHUNK" in spy.prompt  # dulu terpotong di 300 karakter


def test_api_response_excludes_contexts(rag):
    res = rag.ask("baud rate UART")
    assert res.contexts and "contexts" not in res.to_dict()


DAILY_429 = ("429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota', "
             "'details': [{'violations': [{'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier'}]}, "
             "{'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '37s'}]}}")
MINUTE_429 = ("429 RESOURCE_EXHAUSTED. {'error': {'details': [{'violations': [{'quotaId': "
              "'GenerateRequestsPerMinutePerProjectPerModel-FreeTier'}]}, {'retryDelay': '12s'}]}}")


class QuotaErr(Exception):
    def __init__(self, text):
        super().__init__(text)
        self.code = 429


def test_daily_quota_stops_immediately():
    from app.llm import QuotaExhausted

    calls = []

    def fn():
        calls.append(1)
        raise QuotaErr(DAILY_429)

    with pytest.raises(QuotaExhausted):
        with_retry(fn, sleep=lambda s: None)
    assert len(calls) == 1  # tidak membuang waktu mencoba ulang


def test_minute_quota_uses_suggested_delay():
    calls, waits = [], []

    def fn():
        calls.append(1)
        if len(calls) == 1:
            raise QuotaErr(MINUTE_429)
        return "ok"

    assert with_retry(fn, sleep=waits.append) == "ok"
    assert waits == [13]  # retryDelay 12s dari server + 1


def test_judge_stops_on_daily_quota(rag):
    class QuotaJudge:
        def generate(self, system, prompt):
            raise QuotaErr(DAILY_429)

    rag.llm = QuotaJudge()  # menjawab pun kena kuota
    items = [{"question": q, "source": "uart.txt", "reference": "x"} for q in ("a b", "c d", "e f")]
    _, rows = retrieval_metrics(rag, items, 3)
    from app.llm import GeminiLLM, with_retry as wr  # noqa: F401

    class Wrapped:
        def generate(self, s, p):
            return wr(lambda: QuotaJudge().generate(s, p), sleep=lambda x: None)

    rag.llm = Wrapped()
    summary = judge(rag, Wrapped(), items, rows)
    assert rows[0]["error"] == "kuota harian habis"
    assert all("dilewati" in r["error"] for r in rows[1:])
    assert summary["judged"] == "0/3"


def test_judge_stops_after_consecutive_failures(rag):
    class Broken:
        def generate(self, s, p):
            raise ApiErr(500)

    rag.llm = Broken()
    items = [{"question": q, "source": "uart.txt", "reference": "x"} for q in ("a", "b", "c", "d", "e")]
    _, rows = retrieval_metrics(rag, items, 3)
    judge(rag, Broken(), items, rows, max_consecutive_failures=3)
    assert sum("dilewati" in r.get("error", "") for r in rows) == 2


def test_page_level_match_accepts_int_and_list():
    from app.vectorstore import SearchHit
    from eval.run_eval import is_match

    hit = SearchHit(text="x", source="2005.11401v4.pdf", page=5, score=0.8)
    assert is_match(hit, {"source": "2005.11401.pdf", "page": 5})
    assert is_match(hit, {"source": "2005.11401.pdf", "page": [5, 6]})
    assert is_match(hit, {"source": "2005.11401.pdf"})
    assert not is_match(hit, {"source": "2005.11401.pdf", "page": 3})
    assert not is_match(hit, {"source": "2005.11401.pdf", "page": [2, 3]})


def test_write_csv_falls_back_when_file_locked(tmp_path, monkeypatch):
    import eval.run_eval as ev

    locked = str(tmp_path / "results.csv")
    real = ev._write_rows

    def fake_write(rows, path):
        if path == locked:
            raise PermissionError("terbuka di Excel")
        real(rows, path)

    monkeypatch.setattr(ev, "_write_rows", fake_write)
    used = ev.write_csv([{"question": "q", "rank": 1}], locked)
    assert used != locked and used.startswith(str(tmp_path / "results_")) and open(used, encoding="utf-8-sig").read()


def test_append_history_falls_back_when_file_locked(tmp_path, monkeypatch):
    import builtins

    import eval.run_eval as ev

    locked = str(tmp_path / "history.csv")
    real_open = builtins.open

    def fake_open(file, *a, **k):
        if str(file) == locked:
            raise PermissionError("terbuka di Excel")
        return real_open(file, *a, **k)

    monkeypatch.setattr(builtins, "open", fake_open)
    used = ev.append_history(locked, {"note": "x", "mrr": 0.5})
    assert used != locked and "history_" in used
