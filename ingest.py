"""
ingest.py —— 文件异步入库管道（阶段 1）

职责：
  1) SQLite 元信息存储：documents（文件元数据）+ tasks（处理任务与进度）
  2) process_upload：后台任务，读文件 → 切块 → 向量化 → 分批入库，
     每个阶段实时更新任务进度，供 GET /tasks/{task_id} 查询

设计说明：
  - doc_id 用文件内容 sha256：同一文件重传天然幂等（新版先写 staging，成功后再切正式 doc_id 并删旧块）。
    也为阶段 4 的"缓存与失效"打好基础（按 doc_id 失效）。
  - SQLite 用短连接（每次操作开新连接），读写分别发生在请求线程池和
    后台任务线程，短事务不会互相长时间持锁。
"""
import json
import os
import sqlite3
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Tuple

import rag
# 阶段 4：文件重传/更新后按 doc_id 失效掉命中过该文档的检索缓存
from cache import cache

BASE_DIR = Path(__file__).resolve().parent
# 运行环境：development 保留演示 seed；production 必须显式提供管理员初始密码。
APP_ENV = os.getenv("APP_ENV", "development").strip().lower()
# 数据目录可配置：容器里设 DATA_DIR=/app/data 并挂载持久卷，本地默认仍在项目根目录。
DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR))).expanduser()
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "ingest.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id      TEXT PRIMARY KEY,           -- 内容 sha256，同时是向量库元数据里的 doc_id
    filename    TEXT NOT NULL,
    size_bytes  INTEGER NOT NULL,
    sha256      TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'processing',  -- processing / completed / failed
    chunk_count INTEGER NOT NULL DEFAULT 0,
    error       TEXT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tasks (
    task_id    TEXT PRIMARY KEY,
    doc_id     TEXT NOT NULL,
    status     TEXT NOT NULL DEFAULT 'pending',        -- pending / processing / completed / failed
    stage      TEXT NOT NULL DEFAULT '排队中',          -- 当前处理阶段的可读描述
    progress   REAL NOT NULL DEFAULT 0,                -- 0-100
    error      TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
-- 异步研究任务：/ask_jobs 使用，状态落 SQLite，重启后可对账。
CREATE TABLE IF NOT EXISTS ask_jobs (
    job_id      TEXT PRIMARY KEY,
    username    TEXT NOT NULL,
    question    TEXT NOT NULL,
    role        TEXT,
    department  TEXT,
    status      TEXT NOT NULL DEFAULT 'queued',        -- queued / processing / completed / failed
    progress    REAL NOT NULL DEFAULT 0,
    result_json TEXT,
    error       TEXT,
    idem_key    TEXT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_ask_jobs_idem
    ON ask_jobs(username, idem_key);
CREATE INDEX IF NOT EXISTS idx_ask_jobs_status_time
    ON ask_jobs(status, updated_at);
-- 阶段5 Step 1：用户表（替代 auth.py 里写死的 _USERS 字典），密码用 bcrypt 哈希
CREATE TABLE IF NOT EXISTS users (
    username      TEXT PRIMARY KEY,
    password_hash TEXT NOT NULL,                      -- bcrypt 哈希（60 字符）
    role          TEXT NOT NULL,
    department    TEXT NOT NULL,
    is_active     INTEGER NOT NULL DEFAULT 1,
    created_at    TEXT NOT NULL
);
-- 阶段5 Step 1：审计日志表——谁问了什么、看了哪些文档、何时调的 LLM（合规 + 优化数据）
CREATE TABLE IF NOT EXISTS audit_logs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT,
    role          TEXT,
    action        TEXT NOT NULL,                       -- /login /ask /search /upload /tasks /cache/clear
    question      TEXT,                               -- 用户的 question 或 query
    seen_doc_ids  TEXT,                               -- JSON 数组：本次检索命中的 doc_id 列表
    iteration     INTEGER,
    review_score  REAL,
    cache_source  TEXT,
    ip            TEXT,
    user_agent    TEXT,
    latency_ms    INTEGER,
    status_code   INTEGER,
    error         TEXT,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_username_time ON audit_logs(username, created_at);
CREATE INDEX IF NOT EXISTS idx_audit_action_time   ON audit_logs(action, created_at);
"""


def _conn() -> sqlite3.Connection:
    # timeout + busy_timeout：后台入库与请求线程并发写时等待而不是立刻报 locked。
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.execute("PRAGMA busy_timeout = 5000")
    return conn


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def init_db():
    """建表（幂等），应用启动时调用一次。"""
    with _conn() as c:
        c.executescript(_SCHEMA)
        # WAL 提升读写并发；失败不阻断启动（例如只读文件系统）。
        try:
            c.execute("PRAGMA journal_mode=WAL")
        except sqlite3.DatabaseError:
            pass


# ────────────────────────── 用户表（阶段5 Step 1） ──────────────────────────

# 演示用户 seed 配置：表空时自动插这些用户。生产应换真实注册流程。
# 这里只存配置，密码哈希在 seed_users_if_empty 里现算，避免模块级依赖 bcrypt。
_SEED_USERS = [
    {"username": "admin", "password": "admin123", "role": "admin", "department": "admin"},
    {"username": "alice", "password": "alice123", "role": "hr", "department": "hr"},
    {"username": "bob", "password": "bob123", "role": "employee", "department": "tech"},
]


def seed_users_if_empty():
    """users 表为空时创建初始用户。

    - development：沿用原有 3 个演示用户（admin/alice/bob），保证本地演示与测试不变。
    - production：禁止 demo 口令，必须通过 ADMIN_INITIAL_PASSWORD 提供 >=12 位初始密码，
      只创建 admin 一个账号；未提供则启动失败，避免“默认口令上线”。
    """
    try:
        import bcrypt
    except ImportError:
        print("[ingest] bcrypt 未安装，跳过 seed_users（pip install bcrypt）")
        return
    with _conn() as c:
        n = c.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if n > 0:
            return  # 已有用户，不覆盖
        now = _now()
        if APP_ENV in ("production", "prod"):
            admin_password = os.getenv("ADMIN_INITIAL_PASSWORD", "")
            if len(admin_password) < 12:
                raise RuntimeError(
                    "生产环境 users 表为空时必须设置 >=12 位的 ADMIN_INITIAL_PASSWORD，"
                    "禁止使用 admin123 等演示口令上线。"
                )
            users = [{
                "username": os.getenv("ADMIN_USERNAME", "admin"),
                "password": admin_password,
                "role": "admin",
                "department": os.getenv("ADMIN_DEPARTMENT", "admin"),
            }]
        else:
            users = _SEED_USERS
        for u in users:
            pwd_hash = bcrypt.hashpw(u["password"].encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
            c.execute(
                "INSERT INTO users (username, password_hash, role, department, is_active, created_at) "
                "VALUES (?, ?, ?, ?, 1, ?)",
                (u["username"], pwd_hash, u["role"], u["department"], now),
            )
    mode = "生产初始管理员" if APP_ENV in ("production", "prod") else "演示用户"
    print(f"[ingest] 已创建 {len(users)} 个{mode}")


def get_user_by_username(username: str):
    """查单个用户；返回 dict（含 username/password_hash/role/department/is_active）或 None。"""
    with _conn() as c:
        c.row_factory = sqlite3.Row
        row = c.execute(
            "SELECT username, password_hash, role, department, is_active FROM users WHERE username = ?",
            (username,),
        ).fetchone()
    return dict(row) if row else None


def list_users():
    """列全部用户（不含 password_hash）。"""
    with _conn() as c:
        c.row_factory = sqlite3.Row
        rows = c.execute(
            "SELECT username, role, department, is_active, created_at FROM users ORDER BY created_at"
        ).fetchall()
    return [dict(r) for r in rows]


def create_user(username: str, password_hash: str, role: str, department: str) -> bool:
    """新建用户；username 冲突返回 False。"""
    now = _now()
    try:
        with _conn() as c:
            c.execute(
                "INSERT INTO users (username, password_hash, role, department, is_active, created_at) "
                "VALUES (?, ?, ?, ?, 1, ?)",
                (username, password_hash, role, department, now),
            )
        return True
    except sqlite3.IntegrityError:
        return False  # username 已存在


def update_user(username: str, **fields):
    """改用户字段（password_hash / role / department / is_active）。用户不存在返回 False。"""
    if not fields:
        return False
    allowed = {"password_hash", "role", "department", "is_active"}
    sets = ", ".join(f"{k} = ?" for k in fields if k in allowed)
    vals = [v for k, v in fields.items() if k in allowed]
    if not sets:
        return False
    with _conn() as c:
        cur = c.execute(f"UPDATE users SET {sets} WHERE username = ?", (*vals, username))
        return cur.rowcount > 0


def create_document(doc_id: str, filename: str, size_bytes: int, sha256: str):
    now = _now()
    with _conn() as c:
        # INSERT OR REPLACE：同一文件（doc_id=内容sha256）重复上传时幂等覆盖旧记录；
        # 后台任务先在 staging 建新版，成功后再切换并删除旧块。
        c.execute(
            "INSERT OR REPLACE INTO documents (doc_id, filename, size_bytes, sha256, status, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, 'processing', ?, ?)",
            (doc_id, filename, size_bytes, sha256, now, now),
        )


def create_task(doc_id: str) -> str:
    task_id = uuid.uuid4().hex
    now = _now()
    with _conn() as c:
        c.execute(
            "INSERT INTO tasks (task_id, doc_id, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (task_id, doc_id, now, now),
        )
    return task_id


def _update_task(task_id: str, **fields):
    fields["updated_at"] = _now()
    sets = ", ".join(f"{k} = ?" for k in fields)
    with _conn() as c:
        c.execute(f"UPDATE tasks SET {sets} WHERE task_id = ?", (*fields.values(), task_id))


# ────────────────────────── 异步研究任务（/ask_jobs） ──────────────────────────

def create_ask_job(username: str, question: str, role: str, department: str,
                   idem_key: Optional[str] = None) -> Tuple[str, bool]:
    """创建异步研究任务；返回 (job_id, created)。

    同 username+idem_key 重复提交返回已有 job_id 且 created=False。
    """
    if idem_key:
        existing = get_ask_job_by_idem(username, idem_key)
        if existing:
            return existing["job_id"], False
    job_id = uuid.uuid4().hex
    now = _now()
    try:
        with _conn() as c:
            c.execute(
                "INSERT INTO ask_jobs (job_id, username, question, role, department, "
                "status, progress, idem_key, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, 'queued', 0, ?, ?, ?)",
                (job_id, username, question, role, department, idem_key, now, now),
            )
    except sqlite3.IntegrityError:
        # 并发同 key：唯一索引兜底，返回先创建的那一个
        existing = get_ask_job_by_idem(username, idem_key) if idem_key else None
        if existing:
            return existing["job_id"], False
        raise
    return job_id, True


def get_ask_job(job_id: str) -> Optional[dict]:
    with _conn() as c:
        c.row_factory = sqlite3.Row
        row = c.execute(
            "SELECT job_id, username, question, role, department, status, progress, "
            "result_json, error, idem_key, created_at, updated_at "
            "FROM ask_jobs WHERE job_id = ?",
            (job_id,),
        ).fetchone()
    return dict(row) if row else None


def get_ask_job_by_idem(username: str, idem_key: str) -> Optional[dict]:
    with _conn() as c:
        c.row_factory = sqlite3.Row
        row = c.execute(
            "SELECT job_id, username, question, role, department, status, progress, "
            "result_json, error, idem_key, created_at, updated_at "
            "FROM ask_jobs WHERE username = ? AND idem_key = ?",
            (username, idem_key),
        ).fetchone()
    return dict(row) if row else None


def update_ask_job(job_id: str, **fields) -> None:
    """更新任务状态；result 传 dict 时自动序列化为 result_json。"""
    if "result" in fields:
        fields["result_json"] = json.dumps(fields.pop("result"), ensure_ascii=False, default=str)
    fields["updated_at"] = _now()
    allowed = {"status", "progress", "result_json", "error"}
    fields = {k: v for k, v in fields.items() if k in allowed or k == "updated_at"}
    if not fields:
        return
    sets = ", ".join(f"{k} = ?" for k in fields)
    with _conn() as c:
        c.execute(f"UPDATE ask_jobs SET {sets} WHERE job_id = ?", (*fields.values(), job_id))


def reconcile_stale_ask_jobs(max_age_minutes: int = 0) -> int:
    """启动时把上一个进程遗留的 queued/processing 研究任务标记 failed。

    默认为 0 分钟：/ask_jobs 的执行器是进程内线程池，进程重启后旧任务不可能
    自己恢复；早标记 failed 比永远 queued 更诚实。
    """
    cutoff = (datetime.now() - timedelta(minutes=max_age_minutes)).isoformat(timespec="seconds")
    with _conn() as c:
        cur = c.execute(
            "UPDATE ask_jobs SET status='failed', error=?, updated_at=? "
            "WHERE status IN ('queued', 'processing') AND updated_at < ?",
            ("服务重启导致任务中断，请重新提交", _now(), cutoff),
        )
        return cur.rowcount or 0


def _update_document(doc_id: str, **fields):
    fields["updated_at"] = _now()
    sets = ", ".join(f"{k} = ?" for k in fields)
    with _conn() as c:
        c.execute(f"UPDATE documents SET {sets} WHERE doc_id = ?", (*fields.values(), doc_id))


def reconcile_stale_tasks(max_age_minutes: int = 15) -> int:
    """启动时处理“上一个进程留下的” pending/processing 任务。

    BackgroundTasks 不是持久队列，进程重启会丢任务；如果不处理，任务会永远停在
    processing。这里只清理超过 max_age_minutes 未更新的任务，避免多 worker 时
    误伤另一个实例刚接手的任务。
    """
    cutoff = (datetime.now() - timedelta(minutes=max_age_minutes)).isoformat(timespec="seconds")
    recovered = 0
    with _conn() as c:
        rows = c.execute(
            "SELECT task_id, doc_id FROM tasks "
            "WHERE status IN ('pending', 'processing') AND updated_at < ?",
            (cutoff,),
        ).fetchall()
        for task_id, doc_id in rows:
            c.execute(
                "UPDATE tasks SET status='failed', stage='服务重启中断', "
                "error=?, updated_at=? WHERE task_id=?",
                ("服务重启导致任务中断，请重新上传", _now(), task_id),
            )
            c.execute(
                "UPDATE documents SET status='failed', error=?, updated_at=? "
                "WHERE doc_id=? AND status='processing'",
                ("服务重启导致入库中断，请重新上传", _now(), doc_id),
            )
            recovered += 1
    if recovered:
        print(f"[ingest] 启动对账：{recovered} 个中断任务已标记 failed")
    return recovered


def get_task_detail(task_id: str) -> Optional[dict]:
    """查询任务详情，联表带出所属文档的元信息；任务不存在返回 None。"""
    with _conn() as c:
        c.row_factory = sqlite3.Row
        row = c.execute(
            "SELECT t.task_id, t.doc_id, t.status, t.stage, t.progress, t.error, "
            "       t.created_at, t.updated_at, "
            "       d.filename, d.size_bytes, d.chunk_count "
            "FROM tasks t LEFT JOIN documents d ON d.doc_id = t.doc_id "
            "WHERE t.task_id = ?",
            (task_id,),
        ).fetchone()
    return dict(row) if row else None


def _decode(raw: bytes) -> str:
    """解码上传文件：先试 UTF-8，再试 GBK（Windows 常见编码），兜底替换非法字节。"""
    for enc in ("utf-8", "gbk"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def process_upload(task_id: str, doc_id: str, filepath: str, source: str,
                   allowed_roles: str = "", allowed_departments: str = ""):
    """
    后台异步入库管道：解析 → 切块 → 向量化分批入库。

    由 FastAPI BackgroundTasks 在响应返回后的线程池里调用，
    任何异常都捕获并落到任务/文档状态上，不会向外抛。

    :param allowed_roles: 可见角色（逗号分隔原始串，如 "hr,admin"；空=公开）
    :param allowed_departments: 可见部门（逗号分隔原始串；空=公开）
    """
    staging_doc_id = f"{doc_id}__staging__{task_id[:8]}"
    old_ids = []
    try:
        _update_task(task_id, status="processing", stage="解析文件", progress=5)
        text = _decode(Path(filepath).read_bytes())

        _update_task(task_id, stage="切块", progress=15)
        chunks = rag.chunk_text(text)
        if not chunks:
            raise ValueError("文件没有可入库的文本内容")

        # 先记下旧版本块 ID：新版索引成功后再按 ID 精确删旧版，
        # 避免“先删旧块、后索引失败”导致文档从知识库消失。
        _update_task(task_id, stage="准备新版本", progress=18)
        old_ids = rag.get_doc_chunk_ids(doc_id)
        # 同一 task 重试时清理残留的 staging 块
        rag.delete_doc(staging_doc_id)

        def progress_cb(done: int, total: int):
            _update_task(
                task_id,
                stage=f"向量化入库 ({done}/{total} 块)",
                progress=20 + 70 * done / total,
            )

        indexed = rag.index_chunks(
            staging_doc_id, source=source, chunks=chunks,
            progress_cb=progress_cb,
            allowed_roles=allowed_roles, allowed_departments=allowed_departments,
        )

        # 索引全部成功后才切换：把 staging 块的 doc_id 改成正式 doc_id，
        # 再删旧块。中途失败时旧版本保持可检索。
        _update_task(task_id, stage="切换新版本", progress=92)
        promoted = rag.promote_doc(staging_doc_id, doc_id)
        if promoted != indexed:
            raise RuntimeError(f"版本切换块数不一致: indexed={indexed}, promoted={promoted}")
        try:
            rag.delete_doc_ids(old_ids)
        except Exception as e:
            # 旧块清理失败不应让新版本回滚；记录后由运维清理。
            print(f"[ingest] 旧版本块清理失败（doc_id={doc_id[:8]}...）: {e}")

        # 阶段 4：切换后失效命中过该 doc_id 的检索缓存；staging 缓存也一并失效。
        for cache_doc_id in (doc_id, staging_doc_id):
            try:
                cache.invalidate_doc(cache_doc_id)
            except Exception as e:
                # 缓存失效失败不能让入库整体失败——TTL 5 分钟兜底
                print(f"[ingest] 缓存失效失败（doc_id={cache_doc_id[:8]}...）: {e}")

        _update_task(task_id, status="completed", stage="完成", progress=100)
        _update_document(doc_id, status="completed", chunk_count=indexed, error=None)
    except Exception as e:
        # 失败时清理 staging；旧版本块未被删除，仍可检索。
        try:
            rag.delete_doc(staging_doc_id)
        except Exception as cleanup_error:
            print(f"[ingest] staging 清理失败（doc_id={staging_doc_id[:8]}...）: {cleanup_error}")
        _update_task(task_id, status="failed", stage="失败", error=str(e))
        if old_ids:
            _update_document(
                doc_id, status="completed", chunk_count=len(old_ids),
                error=f"更新失败，已保留旧版本: {e}",
            )
        else:
            _update_document(doc_id, status="failed", error=str(e))
