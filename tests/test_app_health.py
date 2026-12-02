"""
test_app_health.py —— livez / readyz 探针测试

readyz 不应依赖 embedding 模型；只检查 LLM Key 与 SQLite。
"""
from fastapi.testclient import TestClient

import app as appmod


def _client():
    return TestClient(appmod.app)


def test_livez_does_not_require_key(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    r = _client().get("/livez")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_readyz_ready_with_key(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    r = _client().get("/readyz")
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "ready"
    assert r.json()["database"] is True


def test_readyz_not_ready_without_key(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    r = _client().get("/readyz")
    assert r.status_code == 503
    assert r.json()["status"] == "not_ready"
