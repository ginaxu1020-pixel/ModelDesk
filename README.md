# ModelDesk

ModelDesk 是面向 OpenRouter 用户的 API 技术支持 Agent，支持 API 接入、认证、限流、模型选择、Credits 和 Token 用量等多轮问答。项目为独立的 API 技术支持演示，与 OpenRouter 官方服务无隶属关系。

## 主要功能与技术栈

- **S2 意图识别与协作路由**：结构化主意图和当前有效附加意图，支持取消、历史任务状态及 General、Technical、Billing、Escalation 分工；分类异常依次由本地 BGE 和 Pattern 备援。
- **Hybrid RAG**：BGE-M3 与 BM25 双路检索、RRF 融合，支持启动预加载，默认 fast 模式。
- **Memory V2**：Redis 完整工作轮次与滚动摘要，ChromaDB 独立情景事件和画像；主动 `read_memory` 回读、相关性筛选与已注入内容去重。
- **Agent Harness**：工具白名单与参数校验、请求 Deadline、只读结果复用、超时与熔断、最终输出保护；Execution Trace，以及可选的 Evidence 和 Memory Trace。

技术栈为 Python 3.12、FastAPI、Anthropic Messages 兼容 SDK、Redis、ChromaDB、BGE-M3、sentence-transformers、PyTorch CPU、BM25、MCP、Docker Compose。

```mermaid
flowchart TD
    U[HTTP /chat] --> M[Memory V2 上下文]
    M --> I[S2 分类及当前任务状态]
    I -->|异常| F[BGE / Pattern 备援]
    I --> R[Agent Orchestrator]
    F --> R
    R --> A[独立或并行 Agent]
    A --> H[Harness / 工具保护]
    H --> K[Hybrid RAG]
    H --> T[模拟工具 / 主动回读]
    K --> A
    T --> A
    A --> C[最终答复及必要汇总]
    C --> S[原子提交及后台归档]
    S --> O[响应 / Trace]
```

## 环境配置与独立部署

需要 Docker Engine 或 Docker Desktop、Compose V2、首次下载所需网络及磁盘空间。以下命令在项目根目录手动执行，Windows PowerShell 示例为：

```powershell
Copy-Item .env.example .env
New-Item -ItemType Directory -Force .cache, data/openrouter_v21, data/runtime, data/eval, data/agent_demo | Out-Null
```

编辑本地 `.env`，填写 `ANTHROPIC_API_KEY`、`ANTHROPIC_MODEL` 和兼容 Messages API 的 `ANTHROPIC_BASE_URL`（使用 SDK 默认服务时可留空），并设置随机、URL 安全的 `REDIS_PASSWORD`。默认本机端口 8010（App）、8011（Chroma）、6389（Redis），structured、fast、BGE 预加载开启。Evidence Trace 和 Memory Trace 默认关闭。Agent 执行参数使用 `MODELDESK_` 前缀，具体默认值见 `.env.example`。Linux 若本机 UID/GID 不是 1000，请在构建前配置 `MODELDESK_UID/GID` 为普通用户的实际值，确保上述本地挂载目录可由容器非 root 用户写入。

### 下载模型与初始化知识库

```sh
docker compose build app
docker compose up -d --wait redis chromadb
docker compose run --rm --no-deps -e HF_HUB_OFFLINE=0 -e TRANSFORMERS_OFFLINE=0 app python scripts/download_models.py
docker compose run --rm --no-deps app python scripts/build_openrouter_kb.py --fetch
docker compose run --rm --no-deps app python scripts/prepare_openrouter.py
docker compose run --rm --no-deps app python scripts/initialize_openrouter.py --host chromadb
docker compose up -d app
```

`data/openrouter_sources.json` 保存 12 篇源文档的 URL 和历史目标 Hash。知识库脚本从合法取得的官方 Markdown 生成 `data/runtime/openrouter/`，使用 `prepare_openrouter.py --strict-original` 可要求精确匹配原 346 片 E4 版本；文档变更则生成独立本地版本，需要匹配的新索引。模型权重、下载文档、缓存和运行数据均仅保存在本地。

打开 `http://127.0.0.1:8010/health`，确认 `startup.ready`、`rag.ready` 和 `memory` 协议。缺资源、Hash 或索引不一致时预加载会报告失败。若复用此前 root 用户创建的数据目录或卷，需要先检查非 root 用户的写权限。

## 使用 Swagger 和多轮 Agent Demo

浏览器打开 `http://127.0.0.1:8010/docs`，调用 `POST /chat`：

```json
{
  "message": "OpenRouter API 返回 401，应该如何排查？",
  "user_id": "demo-account"
}
```

首次响应返回 `conv_id`，后续请求使用相同 `user_id` 和 `conv_id` 继续对话。可为每轮提供不同的 `client_request_id`，查询 `GET /trace/tool/{request_id}` 查看执行轨迹。真实 chat 会调用配置的模型，可能产生费用。

编辑 `experiments/agent_demo/run_demo.py` 的 `MESSAGES` 设置单轮或连续多轮问题，或者使用内置 10 轮记忆场景。默认服务配置下运行：

```sh
python -B experiments/agent_demo/run_demo.py --memory-v2 --require-s2 --no-evidence --no-memory-details --no-open
```

详细受控演示时，将 `.env` 中 `MODELDESK_EVIDENCE_TRACE` 和 `MODELDESK_MEMORY_TRACE` 设为 `true`，手动重新创建 App，随后运行：

```sh
python -B experiments/agent_demo/run_demo.py --memory-v2 --require-s2 --wait-memory --no-open
```

可加 `--recall-scenario` 运行主动历史回读示例。结果保存在 `data/agent_demo/<运行目录>/report.html`，直接在浏览器打开。`--render-only <运行目录> --no-open` 支持离线重绘；`--run-dir`、`--max-turns`、`--resume` 支持新目录与安全续跑。观测源、会话及报告仅供本地使用，公开分享前须脱敏检查。

## 离线验证与限制

使用已有合适 Python 环境（Python 3.11+），先安装 CPU PyTorch，再执行 `pip install -r requirements-hybrid.txt -r requirements-dev.txt`。离线测试可以执行 `python -B -m pytest -q tests experiments/agent_demo/tests`。核心测试基于 Mock、合成输入和临时数据，无需真实 Key、Embedding 下载或 Docker。发布目录的 `release_manifest.json` 记录源码指纹、对应实测开发版本及知识库目标版本。Git 属性固定保留原始文件字节，避免跨平台检出时的换行转换影响 Hash。

账户余额、预算、用量等工具均使用本地模拟数据，无真实账户访问或操作权限。当前模型可能分类或检索误判，有限记忆和工具调用次数也可能造成遗漏。默认仅本机开发演示；公开服务需另行配置访问控制。第三方资源遵循各自许可和使用条款。
