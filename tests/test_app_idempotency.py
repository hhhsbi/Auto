"""
test_app_idempotency.py —— /ask Idempotency-Key 端到端测试

用 TestClient + 假流水线验证：
  - 同一 key 重放返回缓存结果，不重复跑流水线；
  - 相同 key 并发占位返回 409；
  - 不带 key 时行为不变（走原 /ask 缓存/流水线）。
"""
import hashlib
import time

from fastapi.testclient import TestClient

import app as appmod
from auth import UserContext


def _client(username="alice", role="hr", dept="hr"):
    user = UserContext(username=username, role=role, department=dept)
    appmod.app.dependency_overrides[appmod.get_current_user] = lambda: user
    return TestClient(appmod.app)


def _fake_state(question):
    return {
        "final_report": f"report for {question}",
        "sub_questions": ["q1"],
        "iteration": 1,
        "review_score": 9.0,
        "code_images": [],
        "execution_log": "",
        "search_results": [],
    }


def test_same_key_replays_without_rerun(monkeypatch):
    calls = {"n": 0}

    def fake_run(question, **kwargs):
        calls["n"] += 1
        return _fake_state(question)

    monkeypatch.setattr(appmod, "run_research", fake_run)
    client = _client()
    question = f"idem question {time.time_ns()}"
    headers = {"Idempotency-Key": "key-123"}

    r1 = client.post("/ask", json={"question": question}, headers=headers)
    assert r1.status_code == 200, r1.text
    assert calls["n"] == 1
    assert r1.json()["report"] == f"report for {question}"

    r2 = client.post("/ask", json={"question": question}, headers=headers)
    assert r2.status_code == 200, r2.text
    assert calls["n"] == 1
    assert r2.json()["cache_source"] == "idempotent"
    assert r2.json()["report"] == r1.json()["report"]


def test_busy_key_returns_409(monkeypatch):
    monkeypatch.setattr(appmod, "run_research", lambda question, **kw: _fake_state(question))
    client = _client()
    question = f"busy question {time.time_ns()}"
    idem_key = hashlib.sha1(
        f"alice|key-busy|{question}|hr|hr".encode("utf-8")
    ).hexdigest()
    state, _ = appmod.cache_mgr.claim_idempotent(idem_key)
    assert state == "acquired"
    try:
        r = client.post("/ask", json={"question": question},
                        headers={"Idempotency-Key": "key-busy"})
        assert r.status_code == 409, r.text
    finally:
        appmod.cache_mgr.release_idempotent(idem_key)


def test_without_key_still_works(monkeypatch):
    calls = {"n": 0}

    def fake_run(question, **kwargs):
        calls["n"] += 1
        return _fake_state(question)

    monkeypatch.setattr(appmod, "run_research", fake_run)
    client = _client()
    r = client.post("/ask", json={"question": f"no key {time.time_ns()}"})
    assert r.status_code == 200
    assert calls["n"] == 1
