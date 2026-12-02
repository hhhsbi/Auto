"""
cache.py —— 两级缓存 + 失效策略（阶段 4）

设计：
  一级（进程内）：cachetools.TTLCache，TTL 5 分钟兜底防脏数据
  二级（Redis）：跨进程共享，未启 / 异常时优雅降级到只用一级

Key 设计（权限 / 模型版本 / top_k 全进 key，自然失效）：
  retrieve: rag:emb:v2:{query_sha1}:{model_version}:{role_bucket}:{dept_bucket}:{top_k}
  /ask    : ask:{question_sha1}:{model_version}:{role_bucket}:{dept_bucket}
权限/模型变了 key 自然不同；role=None 用 "anon" 占位，未认证只命中公开检索的缓存。
retrieve key 同时带 role 和 department：同角色跨部门不能共享缓存，否则会绕过 RBAC。

失效策略：
  · 文件更新 → invalidate_doc(doc_id)：按 doc_id 反向索引找出命中过该文档的
    query_sha1 列表，再 SCAN 模糊删该 sha1 下所有 role/department/top_k 组合的 key
  · 权限变更 → role 在 key 里，自然失效
  · 模型/embedding 换版本 → EMBEDDING_MODEL_VERSION 常量改了全量失效
  · 手动清 → clear_all()：清 LRU + SCAN rag:* / ask:* 删 Redis
  · TTL 300s 兜底防漏失效的脏数据

反向索引：cache.set_retrieve 时记录 doc_id → set(query_sha1)（存 Redis SET，
LRU 端不维护反向索引——Redis 不可用时反向索引丢失，失效只能暴力清 LRU）。
"""
import hashlib
import json
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from cachetools import TTLCache

try:
    import redis as redis_lib
    HAS_REDIS_LIB = True
except ImportError:
    HAS_REDIS_LIB = False


# ────────────────────────── 全局常量 ──────────────────────────

# embedding 模型版本（rag.py 里改成同款常量；改模型就改这里，全部 key 自动失效）
EMBEDDING_MODEL_VERSION = "paraphrase-multilingual-MiniLM-L12-v2"

TTL_SECONDS = 300          # 5 分钟兜底
LRU_MAXSIZE = 256          # 一级缓存最多缓存多少个 key（retrieve + ask 合用）
CACHE_VERSION = "v2"       # retrieve key 结构版本（加 department 后升级，避免旧 key 复用）
CHAT_OWNER_TTL_SECONDS = 7 * 24 * 3600   # 会话归属保留 7 天
THREAD_OWNER_TTL_SECONDS = 3600          # HITL 线程归属保留 1 小时
IDEMPOTENCY_TTL_SECONDS = 600            # Idempotency-Key 结果/占位保留 10 分钟

_IDEM_PENDING = {"_pending": True}

# 从 .env 读 Redis 配置；不配就用默认值。生产可设 REDIS_URL=redis://user:pwd@host:6379/0
import os
from dotenv import load_dotenv
load_dotenv()
REDIS_HOST = os.getenv("REDIS_HOST", "127.0.0.1")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_DB = int(os.getenv("REDIS_DB", "0"))
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD") or None


# ────────────────────────── 工具函数 ──────────────────────────

def _sha1(text: str) -> str:
    """统一用 sha1（query/question 都较短，sha1 够安全且短）。"""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _bucket(v: Optional[str]) -> str:
    """role / department 统一映射成 key 段：None → anon（未认证只命中公开缓存）。"""
    return (v or "anon").lower()


# ────────────────────────── CacheManager ──────────────────────────

class CacheManager:
    """两级缓存管理器（线程安全：LRU 加锁；Redis 自带连接池线程安全）。"""

    def __init__(self):
        # 一级：进程内 TTLCache；同一进程多线程复用
        self._lru: TTLCache = TTLCache(maxsize=LRU_MAXSIZE, ttl=TTL_SECONDS)
        self._lock = threading.Lock()
        # 二级：Redis（降级）
        self._redis = None
        self._redis_ok = False
        if HAS_REDIS_LIB:
            self._init_redis()

    def _init_redis(self):
        """连 Redis；连不上或不可用就降级（只一级缓存）。"""
        try:
            # protocol=2：兼容 Redis 5.x（不支持 RESP3 HELLO 握手）
            client = redis_lib.Redis(
                host=REDIS_HOST, port=REDIS_PORT, db=REDIS_DB,
                password=REDIS_PASSWORD,
                socket_connect_timeout=1, socket_timeout=1,
                protocol=2,
            )
            client.ping()
            self._redis = client
            self._redis_ok = True
            print(f"[cache] Redis 二级缓存已启用 {REDIS_HOST}:{REDIS_PORT}/{REDIS_DB}")
        except Exception as e:
            print(f"[cache] Redis 不可用，降级为只用一级 LRU：{e}")
            self._redis = None
            self._redis_ok = False

    # ───────── retrieve 缓存 ─────────

    def _retrieve_key(self, query_sha1: str, role_bucket: str,
                      dept_bucket: str, top_k: int) -> str:
        """v2 key：role + department 一起进 key，避免同角色跨部门命中他人缓存。"""
        return (f"rag:emb:{CACHE_VERSION}:{query_sha1}:{EMBEDDING_MODEL_VERSION}:"
                f"{role_bucket}:{dept_bucket}:{top_k}")

    def get_retrieve(self, query: str, top_k: int,
                     role: Optional[str], department: Optional[str]) -> Optional[List[Dict[str, Any]]]:
        """读 retrieve 缓存；命中返回结果，miss 返回 None。"""
        key = self._retrieve_key(_sha1(query), _bucket(role), _bucket(department), top_k)
        # 一级
        with self._lock:
            v = self._lru.get(key)
        if v is not None:
            return v, "lru"  # (value, source) — source 用于验收看是否命中
        # 二级
        if self._redis_ok:
            try:
                raw = self._redis.get(key)
                if raw is not None:
                    val = json.loads(raw)
                    # 写回一级加速下次
                    with self._lock:
                        self._lru[key] = val
                    return val, "redis"
            except Exception:
                pass  # Redis 读失败不能影响主流程
        return None, None

    def set_retrieve(self, query: str, top_k: int,
                     role: Optional[str], department: Optional[str],
                     retrieved: List[Dict[str, Any]]):
        """写 retrieve 缓存 + 维护 doc_id 反向索引。"""
        key = self._retrieve_key(_sha1(query), _bucket(role), _bucket(department), top_k)
        with self._lock:
            self._lru[key] = retrieved
        if not self._redis_ok:
            return
        # 二级 + 反向索引
        try:
            pipe = self._redis.pipeline()
            pipe.set(key, json.dumps(retrieved, ensure_ascii=False), ex=TTL_SECONDS)
            query_sha1 = _sha1(query)
            for res in retrieved:
                did = (res.get("metadata") or {}).get("doc_id")
                if did:
                    pipe.sadd(f"rag:doc:{did}", query_sha1)
                    pipe.expire(f"rag:doc:{did}", TTL_SECONDS * 2)  # 反向索引 TTL 略长
            pipe.execute()
        except Exception:
            pass  # Redis 写失败不影响主流程

    # ───────── /ask 缓存 ─────────

    def _ask_key(self, question_sha1: str, role_bucket: str, dept_bucket: str) -> str:
        return f"ask:{question_sha1}:{EMBEDDING_MODEL_VERSION}:{role_bucket}:{dept_bucket}"

    def get_ask(self, question: str, role: Optional[str],
                department: Optional[str]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        key = self._ask_key(_sha1(question), _bucket(role), _bucket(department))
        with self._lock:
            v = self._lru.get(key)
        if v is not None:
            return v, "lru"
        if self._redis_ok:
            try:
                raw = self._redis.get(key)
                if raw is not None:
                    val = json.loads(raw)
                    with self._lock:
                        self._lru[key] = val
                    return val, "redis"
            except Exception:
                pass
        return None, None

    def set_ask(self, question: str, role: Optional[str],
                department: Optional[str], final_state: Dict[str, Any]):
        key = self._ask_key(_sha1(question), _bucket(role), _bucket(department))
        with self._lock:
            self._lru[key] = final_state
        if not self._redis_ok:
            return
        try:
            self._redis.set(key, json.dumps(final_state, ensure_ascii=False, default=str),
                            ex=TTL_SECONDS)
        except Exception:
            pass

    # ───────── Idempotency-Key（/ask 防重复执行/重复扣费）─────────

    def claim_idempotent(self, key: str) -> Tuple[str, Optional[Dict[str, Any]]]:
        """尝试认领一个幂等键。

        返回 ("cached", 结果) / ("acquired", None) / ("busy", None)。
        Redis 用 SET NX 原子占位；无 Redis 时退回进程内占位。
        """
        if not key:
            return "acquired", None
        redis_key = f"idem:{key}"
        if self._redis_ok and self._redis is not None:
            try:
                if self._redis.set(redis_key, json.dumps(_IDEM_PENDING),
                                   nx=True, ex=IDEMPOTENCY_TTL_SECONDS):
                    return "acquired", None
                raw = self._redis.get(redis_key)
                if raw is None:
                    # 占位刚好过期：再抢一次，避免永远 busy
                    if self._redis.set(redis_key, json.dumps(_IDEM_PENDING),
                                       nx=True, ex=IDEMPOTENCY_TTL_SECONDS):
                        return "acquired", None
                    return "busy", None
                value = json.loads(raw)
                if isinstance(value, dict) and value.get("_pending"):
                    return "busy", None
                return "cached", value
            except Exception as e:
                print(f"[cache] claim_idempotent Redis 失败，降级进程内：{e}", file=sys.stderr)
        now = time.time()
        with self._lock:
            item = self._local_idem.get(key)
            if item is not None and item[1] > now:
                value = item[0]
                if isinstance(value, dict) and value.get("_pending"):
                    return "busy", None
                return "cached", value
            self._local_idem[key] = (dict(_IDEM_PENDING), now + IDEMPOTENCY_TTL_SECONDS)
            return "acquired", None

    def finish_idempotent(self, key: str, value: Dict[str, Any]) -> None:
        """写入幂等结果，供同一 Idempotency-Key 重放。"""
        if not key:
            return
        redis_key = f"idem:{key}"
        if self._redis_ok and self._redis is not None:
            try:
                self._redis.set(redis_key, json.dumps(value, ensure_ascii=False, default=str),
                                ex=IDEMPOTENCY_TTL_SECONDS)
                return
            except Exception as e:
                print(f"[cache] finish_idempotent Redis 失败：{e}", file=sys.stderr)
        with self._lock:
            self._local_idem[key] = (value, time.time() + IDEMPOTENCY_TTL_SECONDS)

    def release_idempotent(self, key: str) -> None:
        """执行失败时释放占位，允许客户端用同一 key 重试。"""
        if not key:
            return
        redis_key = f"idem:{key}"
        if self._redis_ok and self._redis is not None:
            try:
                self._redis.delete(redis_key)
            except Exception:
                pass
        with self._lock:
            self._local_idem.pop(key, None)

    # ───────── 失效 ─────────

    def invalidate_doc(self, doc_id: str) -> Dict[str, int]:
        """
        按 doc_id 失效：找反向索引里命中过该 doc 的 query_sha1 列表，
        删这些 sha1 下所有 role/department/top_k 组合的 key（rag:emb:v2:{sha}:*）。
        Redis 不可用时（反向索引丢失）只能暴力清一级 retrieve 缓存。
        """
        deleted = {"lru_keys": 0, "redis_keys": 0}
        # 收集需要清的 query_sha1 集合
        shas: List[str] = []
        if self._redis_ok:
            try:
                members = self._redis.smembers(f"rag:doc:{doc_id}")
                shas = [m.decode() if isinstance(m, bytes) else m for m in members]
                # 模糊删 Redis：rag:emb:{version}:{sha}:*
                for sha in shas:
                    pattern = f"rag:emb:{CACHE_VERSION}:{sha}:*"
                    for k in self._redis.scan_iter(match=pattern, count=200):
                        self._redis.delete(k)
                        deleted["redis_keys"] += 1
                # 删反向索引本身
                self._redis.delete(f"rag:doc:{doc_id}")
            except Exception as e:
                print(f"[cache] invalidate_doc Redis 操作失败：{e}")
        # 一级：按 sha 前缀删 LRU
        with self._lock:
            for sha in shas:
                prefix = f"rag:emb:{CACHE_VERSION}:{sha}:"
                for k in list(self._lru.keys()):
                    if k.startswith(prefix):
                        del self._lru[k]
                        deleted["lru_keys"] += 1
            # Redis 不可用时反向索引丢失，只能暴力清 retrieve 缓存
            if not self._redis_ok:
                for k in list(self._lru.keys()):
                    if k.startswith("rag:emb:"):
                        del self._lru[k]
                        deleted["lru_keys"] += 1
        return deleted

    def clear_all(self) -> Dict[str, int]:
        """手动清缓存（DELETE /cache/clear）：清一级全部 + 二级 rag:*/ask:* 前缀。"""
        stats = {"lru_keys": 0, "redis_keys": 0}
        with self._lock:
            stats["lru_keys"] = len(self._lru)
            self._lru.clear()
            self._local_idem.clear()
        if self._redis_ok:
            try:
                for pattern in ("rag:emb:*", "rag:doc:*", "ask:*", "idem:*"):
                    for k in self._redis.scan_iter(match=pattern, count=500):
                        self._redis.delete(k)
                        stats["redis_keys"] += 1
            except Exception as e:
                print(f"[cache] clear_all Redis 操作失败：{e}")
        return stats

    # ───────── 状态查询 ─────────

    def stats(self) -> Dict[str, Any]:
        """供 GET /cache/stats 返回，方便验收看缓存命中/规模。"""
        with self._lock:
            lru_size = len(self._lru)
            lru_retrieve = sum(1 for k in self._lru if k.startswith("rag:emb:"))
            lru_ask = sum(1 for k in self._lru if k.startswith("ask:"))
        return {
            "model_version": EMBEDDING_MODEL_VERSION,
            "ttl_seconds": TTL_SECONDS,
            "lru_maxsize": LRU_MAXSIZE,
            "lru_size": lru_size,
            "lru_retrieve_keys": lru_retrieve,
            "lru_ask_keys": lru_ask,
            "redis_enabled": self._redis_ok,
            "redis_host": f"{REDIS_HOST}:{REDIS_PORT}/{REDIS_DB}" if self._redis_ok else None,
        }

    # ────────────────────────── 阶段5 Step 5：多轮对话上下文 ──────────────────────────
    # 存 chat:{session_id} → Redis List；无 Redis 时降级到进程内 dict（多 worker 不共享）
    _local_chat: dict = {}  # fallback：{session_id: [{role,content,ts}, ...]}
    # 归属映射：session/thread → username。只允许创建者（或 admin）访问。
    _local_owners: dict = {}
    _local_threads: dict = {}
    # 幂等键 fallback：{key: (value, expires_at)}
    _local_idem: dict = {}

    @staticmethod
    def _text(raw) -> str:
        """Redis 可能返回 bytes；统一成 str 比较。"""
        if isinstance(raw, bytes):
            return raw.decode("utf-8", errors="replace")
        return str(raw)

    def claim_chat(self, session_id: str, username: str) -> bool:
        """把 session 绑定到 username；已绑定且不是本人则返回 False。

        首次访问自动认领，兼容升级前没有归属信息的旧 session。
        Redis 用 SET NX 保证并发下只有一个赢家；无 Redis 时用进程内 dict。
        """
        if not session_id or not username:
            return False
        key = f"chat:owner:{session_id}"
        if self._redis_ok and self._redis is not None:
            try:
                if self._redis.set(key, username, nx=True, ex=CHAT_OWNER_TTL_SECONDS):
                    return True
                return self._text(self._redis.get(key)) == username
            except Exception as e:
                print(f"[cache] claim_chat Redis 失败，降级进程内：{e}", file=sys.stderr)
        with self._lock:
            owner = self._local_owners.get(session_id)
            if owner is None:
                self._local_owners[session_id] = username
                return True
            return owner == username

    def get_chat_owner(self, session_id: str) -> Optional[str]:
        """返回 session 的归属用户名；未知返回 None。"""
        if not session_id:
            return None
        key = f"chat:owner:{session_id}"
        if self._redis_ok and self._redis is not None:
            try:
                raw = self._redis.get(key)
                if raw is not None:
                    return self._text(raw)
            except Exception:
                pass
        with self._lock:
            return self._local_owners.get(session_id)

    def can_access_chat(self, session_id: str, username: str,
                        role: Optional[str] = None) -> bool:
        """session 访问判定：owner 本人或 admin；无 owner 的旧 session 首次认领。"""
        owner = self.get_chat_owner(session_id)
        if owner is None:
            return self.claim_chat(session_id, username)
        return owner == username or (role or "").lower() == "admin"

    def claim_thread(self, thread_id: str, username: str) -> bool:
        """把 HITL thread 绑定到 username；并发下只有创建者能继续。"""
        if not thread_id or not username:
            return False
        key = f"hitl:owner:{thread_id}"
        if self._redis_ok and self._redis is not None:
            try:
                if self._redis.set(key, username, nx=True, ex=THREAD_OWNER_TTL_SECONDS):
                    return True
                return self._text(self._redis.get(key)) == username
            except Exception as e:
                print(f"[cache] claim_thread Redis 失败，降级进程内：{e}", file=sys.stderr)
        with self._lock:
            owner = self._local_threads.get(thread_id)
            if owner is None:
                self._local_threads[thread_id] = username
                return True
            return owner == username

    def get_thread_owner(self, thread_id: str) -> Optional[str]:
        """返回 HITL thread 的归属用户名；未知/过期返回 None。"""
        if not thread_id:
            return None
        key = f"hitl:owner:{thread_id}"
        if self._redis_ok and self._redis is not None:
            try:
                raw = self._redis.get(key)
                if raw is not None:
                    return self._text(raw)
            except Exception:
                pass
        with self._lock:
            return self._local_threads.get(thread_id)

    def clear_thread(self, thread_id: str) -> None:
        """线程完成后释放归属（HITL 暂停期间不调用）。"""
        key = f"hitl:owner:{thread_id}"
        if self._redis_ok and self._redis is not None:
            try:
                self._redis.delete(key)
            except Exception:
                pass
        with self._lock:
            self._local_threads.pop(thread_id, None)

    def append_chat(self, session_id: str, role: str, content: str) -> None:
        """追加一条对话记录。role="user"/"assistant"；content 是消息文本。
        失败不上抛——会话历史缺失不影响主流程（最坏单轮退化）。"""
        from datetime import datetime
        item = {"role": role, "content": content, "ts": datetime.now().isoformat(timespec="seconds")}
        key = f"chat:{session_id}"
        try:
            if self._redis_ok and self._redis is not None:
                self._redis.rpush(key, json.dumps(item, ensure_ascii=False))
                # 会话历史最多保留 20 轮（40 条），防止无限增长
                self._redis.ltrim(key, -40, -1)
                # 与 owner 同 TTL：owner 过期后历史也消失，避免旧会话被后来者认领。
                self._redis.expire(key, CHAT_OWNER_TTL_SECONDS)
            else:
                self._local_chat.setdefault(session_id, []).append(item)
                # 同样最多 40 条
                if len(self._local_chat[session_id]) > 40:
                    self._local_chat[session_id] = self._local_chat[session_id][-40:]
        except Exception as e:
            print(f"[cache] append_chat 失败（session={session_id}）：{e}", file=sys.stderr)

    def get_chat(self, session_id: str) -> list:
        """取对话历史。返回 list[{role,content,ts}]；无记录返 []。"""
        key = f"chat:{session_id}"
        try:
            if self._redis_ok and self._redis is not None:
                raw = self._redis.lrange(key, 0, -1)
                return [json.loads(x) for x in raw]
            return self._local_chat.get(session_id, [])
        except Exception as e:
            print(f"[cache] get_chat 失败（session={session_id}）：{e}", file=sys.stderr)
            return []

    def clear_chat(self, session_id: str) -> bool:
        """清空指定会话历史与归属（owner）。返回 True=有清到数据。"""
        key = f"chat:{session_id}"
        owner_key = f"chat:owner:{session_id}"
        try:
            if self._redis_ok and self._redis is not None:
                n = self._redis.delete(key)
                n += self._redis.delete(owner_key)
                return n > 0
            removed = False
            with self._lock:
                if session_id in self._local_chat:
                    del self._local_chat[session_id]
                    removed = True
                if session_id in self._local_owners:
                    del self._local_owners[session_id]
                    removed = True
            return removed
        except Exception as e:
            print(f"[cache] clear_chat 失败（session={session_id}）：{e}", file=sys.stderr)
            return False


# ────────────────────────── 模块级单例 ──────────────────────────

cache = CacheManager()
