"""API contract and offline-behaviour tests. No network: the gateway is forced unreachable."""
from __future__ import annotations

import os

os.environ["OPENAI_BASE_URL"] = "http://127.0.0.1:9"
os.environ["OPENAI_API_KEY"] = "dummy"

from fastapi.testclient import TestClient  # noqa: E402

from app.bm25 import BM25Index  # noqa: E402
from app.catalog import load_catalog  # noqa: E402
from app.llm import parse_json_object, repair_truncated  # noqa: E402
from app.main import app  # noqa: E402
from app.retrieval import rrf  # noqa: E402

client = TestClient(app)
CATALOG = load_catalog()


def test_health() -> None:
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_chat_schema_offline_fallback() -> None:
    r = client.post("/chat", json={"messages": [{"role": "user", "content": "Hiring a Java developer with SQL skills"}]})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"reply", "recommendations", "end_of_conversation"}
    assert 1 <= len(body["recommendations"]) <= 10
    for rec in body["recommendations"]:
        assert set(rec) == {"name", "url", "test_type"}
        assert rec["url"] in CATALOG.by_url and CATALOG.by_url[rec["url"]].name == rec["name"]


def test_vague_query_clarifies_offline() -> None:
    r = client.post("/chat", json={"messages": [{"role": "user", "content": "I need an assessment"}]})
    assert r.status_code == 200 and r.json()["recommendations"] == []


def test_malformed_requests_rejected() -> None:
    for bad in ({}, {"messages": []}, {"messages": [{"role": "assistant", "content": "hi"}]},
                {"messages": [{"role": "system", "content": "x"}]}, {"messages": "nope"}):
        assert client.post("/chat", json=bad).status_code == 422


def test_long_history_accepted() -> None:
    msgs = []
    for i in range(8):
        msgs += [{"role": "user", "content": f"Java developer turn {i}"}, {"role": "assistant", "content": "Noted."}]
    msgs.append({"role": "user", "content": "final"})
    assert client.post("/chat", json={"messages": msgs}).status_code == 200


def test_catalog_identity() -> None:
    assert len(CATALOG) == 377
    p = CATALOG.by_name["occupational personality questionnaire opq32r"]
    assert p.test_type == "P"


def test_bm25_exact_skill() -> None:
    hits = BM25Index(CATALOG).search("SQL", top_k=5)
    assert any("SQL" in CATALOG.by_id[pid].name for pid, _ in hits)


def test_rrf_prefers_consensus() -> None:
    fused = rrf([[1, 2, 3], [2, 1, 4]], k=60)
    assert {fused[0][0], fused[1][0]} == {1, 2}


def test_json_parsing_and_salvage() -> None:
    assert parse_json_object('prose {"a": 1} more') == {"a": 1}
    # truncated outer object must not degrade to a nested one
    got = parse_json_object('{"action": "recommend", "requirements": [{"need": "SQL"}, {"need": "Jav', ("action",))
    assert got["action"] == "recommend" and got["requirements"][0] == {"need": "SQL"}
    import pytest
    with pytest.raises(Exception):
        parse_json_object('{"x": {"rankings": {}}', ("rankings",))
    s = repair_truncated('{"rankings": {"0": [3, 7], "1": [1')
    assert s and s["rankings"]["0"] == [3, 7]
