"""
test_ingest.py —— 入库 staging/原子切换回归测试

不连真实 Chroma：monkeypatch rag 的切块/索引/切换函数，验证：
  - 先索引 staging，成功后才 promote 并删旧块；
  - 索引失败时清理 staging、旧版本状态保留 completed；
  - 不会再次出现“先删旧块再索引”的顺序。
"""
import ingest


def _fake_file(tmp_path):
    p = tmp_path / "doc.txt"
    p.write_text("hello world", encoding="utf-8")
    return str(p)


class TestProcessUpload:
    def test_index_then_promote_then_delete_old(self, tmp_path, monkeypatch):
        calls = []
        monkeypatch.setattr(ingest.rag, "chunk_text", lambda text: ["c1", "c2"])
        monkeypatch.setattr(ingest.rag, "get_doc_chunk_ids", lambda doc_id: ["old1", "old2"])
        monkeypatch.setattr(ingest.rag, "delete_doc", lambda doc_id: calls.append(("delete_doc", doc_id)))
        monkeypatch.setattr(ingest.rag, "index_chunks", lambda *a, **k: (calls.append(("index", a[0])), 2)[1])
        monkeypatch.setattr(ingest.rag, "promote_doc", lambda staging, doc: (calls.append(("promote", staging, doc)), 2)[1])
        monkeypatch.setattr(ingest.rag, "delete_doc_ids", lambda ids: calls.append(("delete_ids", ids)))
        monkeypatch.setattr(ingest, "_update_task", lambda task_id, **kw: calls.append(("task", kw.get("status"), kw.get("stage"))))
        monkeypatch.setattr(ingest, "_update_document", lambda doc_id, **kw: calls.append(("doc", kw.get("status"), kw.get("chunk_count"))))
        monkeypatch.setattr(ingest.cache, "invalidate_doc", lambda doc_id: calls.append(("cache", doc_id)))

        ingest.process_upload("task12345678", "docabc", _fake_file(tmp_path), "doc.txt")

        kinds = [c[0] for c in calls]
        assert "delete_doc" in kinds
        assert kinds.index("index") < kinds.index("promote") < kinds.index("delete_ids")
        # 旧块只能在 promote 之后按 ID 删除
        assert ("delete_ids", ["old1", "old2"]) in calls
        assert any(c[0] == "doc" and c[1] == "completed" and c[2] == 2 for c in calls)

    def test_failure_keeps_old_version(self, tmp_path, monkeypatch):
        calls = []
        monkeypatch.setattr(ingest.rag, "chunk_text", lambda text: ["c1"])
        monkeypatch.setattr(ingest.rag, "get_doc_chunk_ids", lambda doc_id: ["old1"])
        monkeypatch.setattr(ingest.rag, "delete_doc", lambda doc_id: calls.append(("delete_doc", doc_id)))
        monkeypatch.setattr(ingest.rag, "index_chunks", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("index boom")))
        monkeypatch.setattr(ingest.rag, "promote_doc", lambda *a, **k: 0)
        monkeypatch.setattr(ingest.rag, "delete_doc_ids", lambda ids: calls.append(("delete_ids", ids)))
        monkeypatch.setattr(ingest, "_update_task", lambda task_id, **kw: calls.append(("task", kw.get("status"), kw.get("stage"))))
        monkeypatch.setattr(ingest, "_update_document", lambda doc_id, **kw: calls.append(("doc", kw.get("status"), kw.get("error"))))
        monkeypatch.setattr(ingest.cache, "invalidate_doc", lambda doc_id: calls.append(("cache", doc_id)))

        ingest.process_upload("task87654321", "docabc", _fake_file(tmp_path), "doc.txt")

        doc_updates = [c for c in calls if c[0] == "doc"]
        assert any(c[1] == "completed" and "保留旧版本" in (c[2] or "") for c in doc_updates)
        # 不应在失败时删除正式 doc 的旧块
        assert ("delete_ids", ["old1"]) not in calls
        assert not any(c == ("doc", "failed", None) for c in calls)
