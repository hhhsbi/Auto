"""
test_app_jobs.py —— /ask_jobs 异步任务 API 回归

验证：
  - POST 返回 202 job_id；后台执行完成后 GET 拿到 result；
  - 任务归属（bob 不能读 alice 的 job）；
  - Idempotency-Key 不重复排队；
  - SSE 事件能收到终态。
"""
import time

from fastapi.testclient import TestClient

import app as appmod
from auth import UserContext


def _client(username="alice", role="hr", dept="hr"):
    user = UserContext(username=username, role=role, department=dept)
    appmod.app.dependency_overrides[appmod.get_current_user] = lambda: user
    return TestClient(appmod.app)


def _fake_run(question, **kwargs):
    time.sleep(0.05)
    return {
        "final_report": f"job report {question}",
        "sub_questions": ["q1"],
        "iteration": 1,
        "review_score": 8.5,
        "code_images": [],
        "execution_log": "",
        "search_results": [],
    }


def _wait_job(client, job_id, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/ask_jobs/{job_id}")
        assert r.status_code == 200, r.text
        if r.json()["status"] in ("completed", "failed"):
            return r.json()
        time.sleep(0.05)
    raise AssertionError("job did not finish in time")


def test_async_job_completes(monkeypatch):
    monkeypatch.setattr(appmod, "run_research", _fake_run)
    client = _client()
    question = f"async job {time.time_ns()}"
    r = client.post("/ask_jobs", json={"question": question})
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    assert r.json()["status"] in ("queued", "processing")

    done = _wait_job(client, job_id)
    assert done["status"] == "completed"
    assert done["result"]["report"] == f"job report {question}"
    assert done["progress"] == 100


def test_job_is_owner_scoped(monkeypatch):
    monkeypatch.setattr(appmod, "run_research", _fake_run)
    client = _client("alice")
    r = client.post("/ask_jobs", json={"question": f"owner job {time.time_ns()}"})
    job_id = r.json()["job_id"]
    _wait_job(client, job_id)

    bob = _client("bob", "employee", "tech")
    r2 = bob.get(f"/ask_jobs/{job_id}")
    assert r2.status_code == 403


def test_job_idempotency(monkeypatch):
    calls = {"n": 0}

    def fake(question, **kwargs):
        calls["n"] += 1
        return _fake_run(question, **kwargs)

    monkeypatch.setattr(appmod, "run_research", fake)
    client = _client()
    question = f"idem job {time.time_ns()}"
    headers = {"Idempotency-Key": "job-key-1"}
    r1 = client.post("/ask_jobs", json={"question": question}, headers=headers)
    r2 = client.post("/ask_jobs", json={"question": question}, headers=headers)
    assert r1.status_code == 202 and r2.status_code == 202
    assert r1.json()["job_id"] == r2.json()["job_id"]
    _wait_job(client, r1.json()["job_id"])
    assert calls["n"] == 1


def test_job_sse_reaches_terminal(monkeypatch):
    monkeypatch.setattr(appmod, "run_research", _fake_run)
    client = _client()
    r = client.post("/ask_jobs", json={"question": f"sse job {time.time_ns()}"})
    job_id = r.json()["job_id"]
    with client.stream("GET", f"/ask_jobs/{job_id}/events") as resp:
        body = "".join(resp.iter_text())
    assert '"status": "completed"' in body or '"status":"completed"' in body
