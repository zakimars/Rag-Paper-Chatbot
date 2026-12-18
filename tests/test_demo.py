"""Test mode demo publik (Hugging Face Space) dan unduhan paper berdasarkan ID."""
import dataclasses
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import api
from tests.test_hybrid import make_pipeline


@pytest.fixture
def client(monkeypatch):
    def _make(**overrides):
        monkeypatch.setattr(api, "settings", dataclasses.replace(api.settings, **overrides))
        api._usage.clear()
        p = make_pipeline("dense")
        api.app.dependency_overrides[api.get_pipeline] = lambda: p
        return TestClient(api.app)
    yield _make
    api.app.dependency_overrides.clear()
    api._usage.clear()


def test_demo_blocks_uploads(client):
    c = client(demo_mode=True)
    r = c.post("/ingest", files=[("files", ("x.txt", b"teks baru"))])
    assert r.status_code == 403 and "demo" in r.json()["detail"]


def test_demo_daily_limit(client):
    c = client(demo_mode=True, demo_daily_limit=2)
    q = {"question": "RAG generator model"}
    assert c.post("/ask", json=q).status_code == 200
    assert c.post("/ask", json=q).status_code == 200
    r = c.post("/ask", json=q)
    assert r.status_code == 429 and "harian" in r.json()["detail"]


def test_health_reports_demo_settings(client):
    body = client(demo_mode=True, demo_max_questions=7).get("/health").json()
    assert body["demo_mode"] is True and body["max_questions_per_session"] == 7


def test_normal_mode_has_no_limits(client):
    c = client(demo_mode=False, demo_daily_limit=1)
    for _ in range(3):
        assert c.post("/ask", json={"question": "RAG generator model"}).status_code == 200
    assert c.post("/ingest", files=[("files", ("x.txt", b"teks baru"))]).status_code == 200
    assert c.get("/health").json()["max_questions_per_session"] == 0


def test_papers_list_and_id_parsing(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import fetch_arxiv

    ids = fetch_arxiv.read_ids("scripts/papers.txt")
    assert len(ids) == 21 and "2005.11401" in ids and len(set(ids)) == 21
    f = tmp_path / "ids.txt"
    f.write_text("# komentar\n2005.11401  # Lewis\n\n2305.06983v2\n", encoding="utf-8")
    assert fetch_arxiv.read_ids(str(f)) == ["2005.11401", "2305.06983v2"]
