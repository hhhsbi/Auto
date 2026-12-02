# AutoResearch —— 基于 LangGraph 的多智能体深度研究系统

AutoResearch 是一个多智能体深度研究系统：输入一个研究问题，系统自动拆解为子问题，
由**规划 / 检索 / 代码执行 / 写作 / 评审**多个角色协作完成研究，经过反思循环迭代修正，
最终输出**带引用来源、含数据分析图表**的结构化报告。

项目已经从一个命令行脚本，演进为带 HTTP 接口、RBAC、两级缓存、异步入库和异步任务的研究服务。
安全、持久化和测试已经过一轮系统加固；检索质量与评估仍是下一步重点，详见文末「已知限制」。

---

## 项目状态

- 可本地运行、可测试、可部署；默认 `development` 模式保留演示账号，适合开发/演示。
- 生产模式（`APP_ENV=production`）采用 fail-closed：弱 JWT 密钥、空管理员密码会直接拒绝启动。
- 已有 **108 个单元/集成测试**，覆盖权限、会话、代码执行、入库、幂等、探针和异步任务。
- 代码执行支持「本机受限进程」和「无网络 Docker 容器」两种后端；本机模式不是 OS 级沙箱，生产推荐 Docker。
- 当前仍是单进程架构：缓存、HITL checkpoint 和异步线程池都在进程内，多 worker 部署需要进一步改造。

---

## 架构

### LangGraph 流水线

```
用户问题
   │
   ▼
router（意图路由：闲聊 / 研究）
   │ chat                         │ research
   ▼                              ▼
chat_node                     planner（拆 3~5 个子问题）
                                  ▼
                             researcher（RAG 检索 + 可选联网）
                                  ▼
                             reflection_planner（资料不足则补子问题）
                                  ▼
                             code_executor（沙箱跑 Python / 画图）
                                  ▼
                             writer（带 [来源N] 引用的报告草稿）
                                  ▼
                             reviewer（评分 + 引用检查）
                                  │ 不合格且未达上限
                                  └──────────► writer 重写
                                  │
                                  ▼
                             final_report
```

### 服务层

```
FastAPI (app.py)
├─ /login /health /livez /readyz
├─ /ask                同步研究
├─ /ask_jobs           异步研究（202 + job_id + SSE）
├─ /search /upload /tasks
├─ /cache/stats /cache/clear
├─ /sessions/{id}      多轮会话
└─ /users /audit/logs  管理接口

JWT + RBAC (auth.py)
   │
   ▼
LangGraph 流水线 (main.py)
   │
   ├─ RAG 检索 (rag.py)：Chroma + 权限 where 先筛再排
   ├─ 两级缓存 (cache.py)：TTLCache + Redis + doc_id 反向索引
   ├─ 异步入库 (ingest.py)：staging doc_id → 切换 → 删旧块
   ├─ 审计/监控 (audit.py / tracing.py)
   └─ 代码执行 (main.py + sandbox_runner.py + sandbox/Dockerfile)
```

### 目录结构

```
agent_AutoResearch/
├── app.py                    # FastAPI 服务层
├── main.py                   # LangGraph 流水线、代码执行、LLM 客户端
├── rag.py                    # 切块、Chroma 检索、权限过滤、token 重切辅助
├── cache.py                  # 两级缓存、会话/HITL/幂等归属
├── ingest.py                 # 文件异步入库、SQLite 元信息、异步研究任务表
├── auth.py                   # JWT、bcrypt、get_current_user / require_admin
├── audit.py                  # 审计日志
├── tracing.py                # LangSmith 封装与优雅降级
├── sandbox_runner.py         # 本机代码执行的进程内审计层
├── static/index.html         # 聊天前端
├── eval/                     # 20 道测试题 + 评估脚本
├── docs/                     # 公开知识库（6 篇示例文档）
├── tests/                    # pytest：权限/缓存/执行器/入库/异步任务/探针
├── sandbox/Dockerfile        # 无网络代码执行镜像
├── scripts/reindex_tokens.py # 已入库块按 token 重切
├── rbac_e2e_test.py          # RBAC 验收脚本
├── verify_alice_ask.py       # RBAC 贯穿写作层验收
├── verify_cache.py           # 缓存验收
├── Dockerfile                # 主服务镜像
├── docker-compose.yml        # app + Redis + 数据卷
├── requirements.txt          # 运行依赖
├── requirements-dev.txt      # pytest / httpx / ruff
├── requirements.lock         # 锁定版本
├── ruff.toml                 # CI lint 配置
├── .env.example              # 环境变量模板
└── script.md                 # 演示脚本
```

---

## 功能特性

### 研究流水线

- **自动问题拆解**：Planner 把大问题拆成可检索子问题。
- **RAG 检索**：Chroma + 多语言 Sentence-BERT，按语义召回知识库片段。
- **反思循环**：Reviewer 打分并检查引用，不合格打回 Writer，最多 `MAX_ITERATIONS` 轮。
- **代码分析**：在受限子进程中运行 LLM 生成的 pandas/matplotlib 代码，输出图表到 `outputs/`。
- **带引用报告**：事实标注 `[来源N]`，越界引用会被程序化校验并降分。
- **可量化评估**：20 道跨领域测试题，输出引用准确率/答案质量。

### 安全与可靠性

- **JWT + RBAC**：角色/部门标签写入文档元数据，Chroma `where` 先筛后排；上传仅 admin。
- **会话归属**：session 和 HITL `thread_id` 绑定用户名，他人访问返回 403/404。
- **缓存权限隔离**：retrieve key 含 `role + department + model_version + top_k`，同角色跨部门不共享。
- **生产 fail-closed**：`APP_ENV=production` 拒绝弱/默认 JWT 密钥；首次启动要求强管理员密码。
- **入库原子切换**：先写 staging doc_id，成功后 promote 正式 doc_id，再按旧块 ID 删除；失败保留旧版本。
- **幂等**：`/ask` 和 `/ask_jobs` 支持 `Idempotency-Key`，重放返回缓存，并发占位返回 409。
- **异步任务**：`/ask_jobs` 立即返回 202，SQLite 记录状态，后台线程执行，支持轮询和 SSE。
- **启动探针**：`/livez` 不依赖 Key/模型；`/readyz` 检查 Key + SQLite。
- **代码执行双后端**：
  - local：AST 白名单 + 环境变量白名单 + 超时杀进程树 + 输出白名单 + 进程内审计；
  - docker：`--network none --read-only --cap-drop ALL --pids-limit 128 --memory 512m`。

### 可观测性

- LangSmith 全节点 trace；未安装/未配 Key 自动降级。
- 审计日志记录登录、检索、研究、上传、用户管理。
- 结构化应用日志（`logs/app.log`，按大小轮转）。
- `/cache/stats` 查看 LRU/Redis 状态；`/readyz` 用于负载探针。

---

## 技术栈

| 层 | 选型 |
|---|---|
| 语言 | Python 3.10+（本机验证 3.12） |
| LLM | DeepSeek（OpenAI 兼容，`deepseek-chat`） |
| 编排 | LangGraph `StateGraph` + 条件边 |
| 向量库 | Chroma（本地持久化） |
| Embedding | `paraphrase-multilingual-MiniLM-L12-v2`（`max_seq_length` 默认 256） |
| Web | FastAPI + uvicorn + pydantic |
| 认证 | JWT HS256 + bcrypt |
| 缓存 | `cachetools.TTLCache` + Redis（可选） |
| 元信息 | SQLite（documents/tasks/users/audit_logs/ask_jobs） |
| 监控 | langsmith（可选） |
| 数据分析 | pandas / numpy / matplotlib |
| 代码隔离 | 本机受限进程 / 无网络 Docker |

---

## 快速开始

### 0. 进入项目根目录

```bash
cd agent_AutoResearch
```

所有命令都在项目根目录执行，否则相对路径 `./docs`、`./chroma_data` 会找不到。

### 1. 安装依赖

```bash
pip install -r requirements.txt
# 跑测试再加：
pip install -r requirements-dev.txt
```

### 2. 配置环境变量

复制 `.env.example` 为 `.env`（`.env` 已被 `.gitignore` 忽略）：

```bash
APP_ENV=development

DEEPSEEK_API_KEY=你的密钥
JWT_SECRET=你的随机字符串
# ADMIN_INITIAL_PASSWORD=...   # APP_ENV=production 且 users 表为空时必填

LANGCHAIN_API_KEY=ls_xxx       # 可选，不配自动降级
LANGCHAIN_PROJECT=AutoResearch
REDIS_HOST=127.0.0.1
REDIS_PORT=6379
# DATA_DIR=./data              # 可选；容器内为 /app/data
# ENABLE_CODE_EXEC=true
# CODE_EXEC_BACKEND=local      # local / docker
# CODE_EXEC_IMAGE=autoresearch-sandbox:latest
# ASK_JOB_WORKERS=2
# EMBEDDING_MAX_SEQ_LENGTH=256
```

> 无 `DEEPSEEK_API_KEY` 也能启动并访问 `/health`、`/livez`；只有调用 LLM 的接口会返回配置错误。
> `APP_ENV=production` 时，`JWT_SECRET` 必须 ≥32 字符且不是已知默认值；`users` 表为空时必须提供 ≥12 位 `ADMIN_INITIAL_PASSWORD`，否则拒绝启动。

### 3. 启动 Redis（可选）

```bash
# 未装 Redis 也能跑：cache 自动降级为只用一级 LRU
redis-server
```

### 4. 构建代码执行沙箱（可选，生产推荐）

```bash
docker build -t autoresearch-sandbox:latest -f sandbox/Dockerfile sandbox
# .env 中设置 CODE_EXEC_BACKEND=docker
```

若 Docker Hub 不可达，可换基础镜像 / PyPI 源：

```bash
docker build -t autoresearch-sandbox:latest \
  --build-arg BASE_IMAGE=docker.m.daocloud.io/library/python:3.11-slim \
  --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
  -f sandbox/Dockerfile sandbox
```

> 镜像内需要 pandas/numpy/matplotlib；本机网络受限时镜像构建可能较慢。local 模式不依赖该镜像。

### 5. 启动服务（三选一）

**HTTP 服务（推荐）**

```bash
uvicorn app:app --reload --port 8000
```

首次启动若知识库为空，会加载 embedding 并索引 `docs/`；已有索引时启动只做配置/DB 检查。
看到 `Application startup complete.` 即就绪。

**CLI**

```bash
python main.py
```

**评估**

```bash
python eval/evaluate.py
```

### 6. 可选：把已入库块重切成 token 级

默认仍使用 500 字符切块；若要让 chunk 真正落在 embedding token 窗口内，先备份 `chroma_data/`，再执行：

```bash
python scripts/reindex_tokens.py              # dry-run
python scripts/reindex_tokens.py --apply      # 写入
```

脚本保留 source/doc_id/权限标签，不需要重新上传原文。

---

## 用接口

### 健康与登录

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/livez
curl http://127.0.0.1:8000/readyz

curl -X POST http://127.0.0.1:8000/login \
  -H "Content-Type: application/json" \
  -d '{"username":"admin","password":"admin123"}'
```

### 同步研究

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -H "Idempotency-Key: demo-001" \
  --max-time 300 \
  -d '{"question":"猫有哪些生活习性？"}'
```

### 异步研究（推荐长任务）

```bash
# 提交，立即返回 202 + job_id
curl -X POST http://127.0.0.1:8000/ask_jobs \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -H "Idempotency-Key: job-001" \
  -d '{"question":"新能源电池回收技术有哪些环境风险？"}'

# 轮询
curl http://127.0.0.1:8000/ask_jobs/<job_id> \
  -H "Authorization: Bearer <token>"

# SSE
curl -N http://127.0.0.1:8000/ask_jobs/<job_id>/events \
  -H "Authorization: Bearer <token>"
```

### 检索 / 上传 / 缓存

```bash
curl -X POST http://127.0.0.1:8000/search \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d '{"query":"薪资等级","top_k":5}'

curl -X POST "http://127.0.0.1:8000/upload?roles=hr" \
  -H "Authorization: Bearer <admin_token>" \
  -F "file=@docs/宠物百科.txt"

curl http://127.0.0.1:8000/cache/stats -H "Authorization: Bearer <token>"
```

> Windows 控制台 `curl -d '中文'` 可能按 GBK 发送导致 400；建议用 UTF-8 文件 `--data-binary @file`，或用 Python/Postman/Invoke-RestMethod。

---

## 演示用户

`development` 模式首次启动时，若 `users` 表为空会创建以下账号（bcrypt 哈希）：

| 用户 | 密码 | 角色 | 部门 | 权限 |
|---|---|---|---|---|
| admin | admin123 | admin | admin | 全库可见 + 唯一可上传 |
| alice | alice123 | hr | hr | hr 机密 + 公开 |
| bob | bob123 | employee | tech | tech 机密 + 公开 |

生产模式不会创建这些演示账号；只按 `ADMIN_INITIAL_PASSWORD` 创建管理员。

---

## 接口清单

| 方法 | 路径 | 鉴权 | 说明 |
|---|---|---|---|
| POST | `/login` | 无 | 用户名密码换 JWT |
| GET | `/health` | 无 | 健康检查（块数/联网开关/迭代数） |
| GET | `/livez` | 无 | 存活探针 |
| GET | `/readyz` | 无 | 就绪探针（Key + SQLite） |
| POST | `/ask` | 登录 | 同步研究；支持 `Idempotency-Key` |
| POST | `/ask_jobs` | 登录 | 异步研究，202 + job_id |
| GET | `/ask_jobs/{id}` | 登录 | 任务状态/结果（本人或 admin） |
| GET | `/ask_jobs/{id}/events` | 登录 | SSE 任务进度 |
| POST | `/search` | 登录 | 直接检索（RBAC 测试用） |
| POST | `/upload` | 仅 admin | 上传知识库文件，返回 task_id |
| GET | `/tasks/{id}` | 登录 | 文件入库进度 |
| GET | `/cache/stats` | 登录 | 缓存规模/Redis 状态 |
| DELETE | `/cache/clear` | 仅 admin | 清空 LRU + Redis |
| GET | `/sessions/{id}` | 登录 | 多轮会话历史（本人或 admin） |
| DELETE | `/sessions/{id}` | 登录 | 清空会话（本人或 admin） |
| GET | `/users` | 仅 admin | 用户列表 |
| POST | `/users` | 仅 admin | 创建用户 |
| PATCH | `/users/{name}` | 仅 admin | 改密/角色/部门/停用 |
| GET | `/audit/logs` | 仅 admin | 审计日志查询 |

---

## 测试与验收

### 单元/集成测试

```bash
pytest tests/ -q
# 当前：108 passed
```

覆盖：

- 缓存权限维度（role + department）
- 会话/HITL 归属与越权
- 代码执行 AST/环境/网络/写路径拦截
- 入库 staging、失败保留旧版本
- 评审评分解析与越界引用
- `/ask` 幂等、`/ask_jobs` 完成/归属/幂等/SSE
- `/livez`、`/readyz`

不需要真实 LLM Key；测试使用假 Key/假流水线。

### 代码检查

```bash
ruff check app.py main.py rag.py cache.py auth.py ingest.py audit.py tracing.py sandbox_runner.py tests
# All checks passed
```

### 验收脚本

```bash
python rbac_e2e_test.py     # RBAC 检索层 17 项
python verify_alice_ask.py  # RBAC 贯穿写作层
python verify_cache.py      # 缓存命中/失效/全清 16 项
```

这些脚本需要已启动服务和有效数据；不是 CI 的替代品。

---

## 评估

评估集已从 10 题扩展到 20 题（知识库内 16 / 代码执行 2 / 知识库外 2）：

```bash
python eval/evaluate.py
```

指标：

| 指标 | 优化前（无反思） | 优化后（有反思） |
|---|---:|---:|
| 平均引用准确率 | ___% | ___% |
| 平均答案质量（0-100） | ___ | ___ |

> 当前评估集仍偏小（6 篇示例文档），裁判模型与生成模型同源；数字仅供开发参考，不应作为生产质量结论。

---

## 安全与生产注意事项

1. **生产必须设置 `APP_ENV=production`**，并提供强 `JWT_SECRET` 和管理员初始密码；否则服务拒绝启动。
2. **代码执行**：local 模式是“受限进程 + 审计”，不是 OS 沙箱；生产请构建 `sandbox/Dockerfile` 并设置 `CODE_EXEC_BACKEND=docker`。容器内以 root 运行，但 `--cap-drop ALL`、`--read-only`、`--network none`、pids/mem 限制同时生效。
3. **数据持久化**：`DATA_DIR` 指向持久卷；Docker Compose 默认挂载 `./data:/app/data`。`chroma_data/`、`uploads/` 也需持久化。
4. **Redis**：Compose 默认只绑定 `127.0.0.1:6379`，无密码；生产若暴露 Redis，请加密码/网络隔离。
5. **单进程限制**：LRU、HITL checkpoint、`/ask_jobs` 线程池都在进程内；多 worker 水平扩展前需外置状态/队列。
6. **密钥**：`.env` 不入库；不要提交 `ingest.db`、`chroma_data/`、`uploads/`、`logs/`。
7. **Docker 沙箱镜像**：仓库只提供 Dockerfile，不提交镜像；需要在本机构建。

---

## 已知限制 / 下一步

- **P1-4 评估**：20 题仍偏少，裁判同源；下一步扩到 100+ 题、hard negative、独立裁判/人工抽检、置信区间。
- **P1-5 切块**：默认仍是 500 字符；已提供 token 重切脚本，需备份后执行并做召回对比。
- **P1-6 引用校验**：已有越界引用检查，尚无逐句 entailment/自动修复。
- **P2**：文档 CRUD、前端报告视图（图表/来源/导出）、Prometheus 指标、成本/token 报表、多实例压测。
- **本地体验**：`/ask` 仍同步；长任务请用 `/ask_jobs`。

---

## 许可

未声明许可证；使用前请确认仓库所有者的授权。
