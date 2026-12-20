# ModelDesk

ModelDesk 是面向 OpenRouter 用户的 AI API 技术支持 Agent 项目，基于 EchoMind 客服多 Agent 后端进行授权改造。围绕 API 接入、认证、限流、模型选择、Credits 与 Token 用量等问题提供多轮问答、知识检索及低风险排障。账户、余额和用量工具使用本地模拟数据，项目与 OpenRouter 官方服务无隶属关系。

## 核心功能

- **A8 结构化意图识别与 C2b 协作路由**：区分主意图、独立附加诉求、背景信息和否定意图；General、Technical、Billing、Escalation 四类 Agent 分工。
- **Hybrid RAG**：OpenRouter 文档结构切片，BGE-M3（1024 维）与 BM25 双路召回，RRF 融合，支持 fast 及可选重排模式。
- **Agent Harness**：工具白名单、Schema 校验、最大模型请求轮数、成功只读结果复用、超时、熔断与降级；共享 Embedding 服务及启动预加载。
- **上下文与观测**：Redis 工作记忆、ChromaDB 情景记忆和画像、Skills、Execution Trace、可选 Evidence Trace、模型调用与 Token 统计。
- **实验演示**：单轮或连续多轮 HTTP 客户端生成本地 HTML 执行报告。保留核心 Mock、切片及检索实验代码。

## 技术栈与目录

Python 3.12（本地脚本兼容 3.11+）、FastAPI、Anthropic Messages 兼容 SDK、Redis、ChromaDB、PyTorch CPU、sentence-transformers、BM25、MCP、Docker Compose。

```text
api/                 HTTP 与 MCP 入口
agents/              四类 Agent、编排、角色工具
core/                意图、Embedding、预算、追踪、Skills
tooling/             混合检索、MCP、工具保护
memory/ monitor/     记忆与监控
evaluation/          评测框架
skills/ config/      角色规范与配置
scripts/             文档构建、初始化、核心实验
data/                模拟业务数据、来源清单、模拟知识
experiments/agent_demo/  单轮/多轮演示、HTML 报告
tests/               离线 Mock 与协议回归
```

## 快速开始

需要 Docker Engine/Desktop、Compose V2、初次下载所需网络和足够的磁盘空间（CPU 镜像、BGE-M3 权重及向量索引占用数 GB）。CPU 可运行，首次模型准备与知识入库耗时因机器而异。

从项目根目录复制配置模板。Windows PowerShell 使用 `Copy-Item .env.example .env`，Linux/macOS 使用 `cp .env.example .env`。编辑自己的 `.env`：

| 环境变量 | 含义 |
|---|---|
| `ANTHROPIC_API_KEY` | Anthropic Messages 兼容服务的真实凭据，仅在本地填写 |
| `ANTHROPIC_MODEL` / `ANTHROPIC_BASE_URL` | 服务对应模型 ID / 兼容 API 地址，官方 Anthropic 可留空地址 |
| `REDIS_PASSWORD` | 自行生成长随机字母数字密码，便于 Redis URL 使用 |
| `MODELDESK_APP_PORT` | 默认 8010；与已有服务冲突时修改 |
| `MODELDESK_INTENT_STRATEGY` | 默认 structured |
| `MODELDESK_OPENROUTER_RAG_MODE` | 默认 fast，可选 accurate（可能调用重排模型） |
| `MODELDESK_RAG_PRELOAD` | 默认 true，启动时检查索引并加载模型 |
| `MODELDESK_EVIDENCE_TRACE` | 默认 false，需要详细演示时开启 |
| `MODELDESK_BGE_REVISION` | 固定 BGE-M3 快照版本；修改后需重新建立对应索引 |

### 首次部署与知识库初始化

以下是使用者手动在发布项目执行的命令。模型和文档下载到本地忽略目录，运行时 BGE 强制离线加载。

```sh
docker compose build app
docker compose up -d --wait redis chromadb
docker compose run --rm --no-deps -e HF_HUB_OFFLINE=0 -e TRANSFORMERS_OFFLINE=0 app python scripts/download_models.py
docker compose run --rm --no-deps app python scripts/build_openrouter_kb.py --fetch
docker compose run --rm --no-deps app python scripts/prepare_openrouter.py
docker compose run --rm --no-deps app python scripts/initialize_openrouter.py --host chromadb
docker compose up -d app
```

Windows 如 Compose 插件分发异常，可直接调用已安装的 Compose 可执行文件并使用相同参数。端口限制为本机访问。

`data/openrouter_sources.json` 保存原 12 篇来源 URL 与版本 Hash；`build_openrouter_kb.py` 只获取这些官方 Markdown，`prepare_openrouter.py` 复用原修订切片算法，生成 `data/runtime/openrouter/{chunks,manifest}.json`。下载内容仍需遵循各来源的许可和使用条款，也可将合法取得的 Markdown 放入 `data/openrouter_v21/raw/` 后省略 `--fetch`。若要求精确复现原 346 段快照，给 prepare 命令增加 `--strict-original`。官方文档可能随时间更新，此时生成的本地新版本会记录不同 Hash、片段数和版本，历史评测结果不能直接套用。

初始化完成后打开 `http://127.0.0.1:8010/health`，确认 `startup.ready=true` 与 `rag.ready=true`。若缺少资源或索引版本不匹配，App 将无法完成预加载。使用与当前片段匹配的独立 Chroma 数据卷重新初始化。模型缓存及运行数据需在本地保留；更新文档或模型时避免混用不同版本的索引。

### Swagger UI

浏览器打开 `http://127.0.0.1:8010/docs`（若修改端口请同步替换）。调用 `POST /chat`：

```json
{
  "message": "OpenRouter API 返回 401，应该如何排查？",
  "user_id": "demo-account"
}
```

首次请求由后端创建会话。后续请求携带同一 `user_id`、响应返回的 `conv_id`，即可继续多轮对话。每次请求可携带新的 `client_request_id`。通过 `GET /trace/tool/{request_id}` 查看执行轨迹。真实 chat 会调用配置的模型服务并可能产生费用。默认 development 仅用于本机演示。

### Agent Demo

编辑 `experiments/agent_demo/run_demo.py` 顶部的 `MESSAGES`。列表包含一个问题时为单轮，多个问题时按顺序复用新建会话。例如：

```python
MESSAGES = ["我的 API 返回 429。", "但演示账户还有余额，应该怎么办？"]
```

在已启动的服务上手动运行：

```sh
python -B experiments/agent_demo/run_demo.py --no-open
```

若修改服务端口，同时修改脚本 `BASE_URL`。输出为 `data/agent_demo/<运行目录>/report.html`；可使用 `--render-only <运行目录> --no-open` 离线重新渲染。默认显示 Execution Trace；如需详细 Evidence，设置 `MODELDESK_EVIDENCE_TRACE=true` 并重新创建 App，使用受控演示身份 `demo-account`。Evidence 文件通过 Compose 数据挂载保存到本地。报告、会话标识、模型输出和证据仅供本地使用，公开分享前需另行检查。发布版不携带历史真实评测及示例报告。

## 离线测试

使用独立 Python 环境（Python 3.11+）安装项目依赖及测试依赖后执行：

```sh
python -m pip install torch==2.5.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-hybrid.txt -r requirements-dev.txt
python -B -m pytest -q tests experiments/agent_demo/tests/test_agent_demo.py
```

核心测试使用 Mock、本地合成输入和临时数据；无需真实 API Key、模型下载或 Docker。检索对照脚本 `scripts/evaluate_openrouter_offline.py` 需要使用者生成官方语料及本地模型，会建立独立实验索引。历史消融、冻结重放及真实 HTTP/DeepEval 原始响应留在开发工程，未包含于发布版。当前发布副本通过静态检查和本地 Mock；独立镜像构建、首次在线下载和完整服务验收尚待使用者实际运行。
