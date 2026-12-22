---
title: Setup and Run HiveMemory
status: current
owner: project
scope: installation-development-docker-startup-and-harness-plugin-entry
code_paths:
  - pyproject.toml
  - docker/Dockerfile
  - docker/docker-compose.yml
  - frontend/package.json
  - frontend/vite.config.ts
  - src/hivememory/server/__main__.py
  - src/hivememory/server/app.py
  - src/hivememory/server/management_credential.py
  - scripts/hivememory-dev.sh
  - scripts/hivememory-dev.env.example
related_contracts:
  - docs/contracts/routes-and-events.md
related_docs:
  - docs/help/claude-code-plugin.md
  - docs/help/deepseek-harness-plugin.md
  - docs/help/codex-plugin.md
  - docs/help/pi-plugin.md
last_reviewed: 2026-12-22
---

# 安装与启动 HiveMemory

只想使用 HiveMemory、不做开发时，在 Windows 上安装桌面客户端即可，见[使用桌面客户端](./desktop-client.md)。以下是从源码运行的方式。

HiveMemory 当前提供两条明确运行路径：Docker 将前端、后端与 Qdrant 组合为一套本地服务；开发模式则分别运行 Qdrant、Python 后端和 Vite 前端。在 WSL/Linux 上，开发模式也可以交给脚本管理，脚本另有不需要 Docker 的长期运行模式（第 4.5 节）。请先选择一条路径，不要把两套端口和启动命令混用。服务运行起来之后，可以按第 9 节把 Claude Code、DeepSeek Harness 等外部 harness 接入 HiveMemory：对话回流与记忆访问。

## 1. 前置条件

共同要求：

- Git；
- 可用的 LLM Provider API key；
- 能够下载 Python、Node 或模型依赖的网络环境。

Docker 路径还需要 Docker Engine 与 Compose v2。开发路径需要：

- Python 3.12 或更高版本，它使用的 SQLite 为 3.35 或更高：`python -c "import sqlite3; print(sqlite3.sqlite_version)"` 可以查看。Windows 上 python.org 的安装包与 uv 管理的 Python 都满足；在较旧的 Linux 发行版上使用链接系统库的 Python 时要先确认；
- Node.js 20 LTS 或更高版本，以及 npm；
- 可访问的 Qdrant，本文使用 Docker 单独启动。

Qdrant 服务端与依赖中的 `qdrant-client` 保持同一小版本，当前为 1.19：Compose 使用 `qdrant/qdrant:v1.19.2`，脚本模式下 `QDRANT_BIN` 也应指向 1.19.x 的可执行文件。两者一起升级。已有数据时，Qdrant 只能逐个小版本升级，每个中间小版本都要换成它的最新补丁版本启动一次，完成存储迁移（例如从 1.16.3 依次经 1.17.1、1.18.3 再到 1.19.2），单节点也不能跳过。升级后不能降级，升级前先在 Qdrant 停止时备份存储目录或数据卷。

首次构建或运行可能下载 Embedding/Reranker 模型，需要数 GB 磁盘空间和较长等待时间。GPU 不是当前默认运行的必需条件。

## 2. 获取源码与准备凭证

```text
git clone https://github.com/artemis03976/HiveMemory.git
cd HiveMemory
```

在 PowerShell 中复制环境变量模板：

```powershell
Copy-Item -LiteralPath 'configs/.env.example' -Destination '.env'
```

在 Bash 中：

```bash
cp configs/.env.example .env
```

至少把默认模型对应的 Provider key 改为真实值：

```env
HIVEMEMORY__PROVIDERS__DEEPSEEK__API_KEY=sk-...
HIVEMEMORY__PROVIDERS__DEEPSEEK__API_BASE=https://api.deepseek.com
```

首次启动时从模板生成的 `configs/models.yaml` 将 `deepseek-chat` 标为默认模型，并通过 `provider: deepseek` 引用上述凭证。不要把真实密钥写入 `configs/config.yaml`、`configs/config.local.yaml` 或 `configs/models.yaml`。其他配置方式见[配置指南](./configuration.md)。

## 3. 路径 A：Docker 一体化运行

从仓库根目录执行：

```text
docker compose -f docker/docker-compose.yml up -d --build
```

Compose 会启动：

- `hivememory-app`：FastAPI、构建后的 React 前端和配置挂载；
- `qdrant`：向量存储。

打开：

- Web UI：`http://localhost:8000`
- Liveness：`http://localhost:8000/health`
- Readiness：`http://localhost:8000/health/ready`

Compose 只在宿主的本机地址上开放 `8000`；需要从其他机器访问时，自行把 `docker/docker-compose.yml` 中的端口映射改回 `8000:8000`。页面会自动取得管理凭据，在终端中调用管理接口见第 4.3 节。

Qdrant HTTP/gRPC 分别暴露在 `6333/6334`，Qdrant 镜像自带的管理界面位于 `http://localhost:6333/dashboard`。

Dockerfile 默认在镜像构建阶段预下载模型，经运行时同一套配置加载与模型服务完成，模型落在配置的 `cache_dir`（默认 `data/model_cache`），运行时直接使用，因此首次 `--build` 可能耗时很长；运行容器仍会在后台完成模型 warmup。Compose healthcheck 当前检查 `/health`，它只证明 Web 服务存活，不代表模型已经 ready。

## 4. 路径 B：本地开发

### 4.1 只启动 Qdrant

```text
docker compose -f docker/docker-compose.yml up -d qdrant
```

本地后端默认连接 `127.0.0.1:6333/6334`。

### 4.2 创建 Python 环境

PowerShell：

```powershell
python -m venv .venv
& '.\.venv\Scripts\Activate.ps1'
python -m pip install -e '.[dev]'
```

Bash：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

如果只运行服务、不需要测试工具，可以安装 `-e .`。

安装后可以核对当前代码版本：

```text
python -c "import hivememory; print(hivememory.__version__)"
```

### 4.3 启动后端

```text
hivememory-server
```

包脚本调用 `hivememory.server.__main__`，默认只监听本机地址 `127.0.0.1:8769`；需要对外监听时，以环境变量 `HIVEMEMORY_BACKEND_HOST` 显式指定（例如 `0.0.0.0`）；端口以 `HIVEMEMORY_BACKEND_PORT` 指定。启动后检查：

```text
curl http://localhost:8769/health
curl http://localhost:8769/health/ready
```

`/health/ready` 在模型尚未完成后台预热时返回 HTTP 503 与 `warming_up`，这是可预期状态；模型加载失败时返回 503 与 `model_load_failed`，并在 `failed_models` 中列出失败的模型。若服务进程退出、长时间无法 ready 或报告加载失败，再进入排障。

ready 表示嵌入与重排模型都至少成功加载过一次，不表示模型此刻在内存中。默认配置下模型空闲一段时间后卸载、归还内存（嵌入模型 30 分钟、重排模型 10 分钟），`/health/ready` 仍为 ready；卸载后的首次使用要重新加载模型，单个模型约需 1～3 秒，首次检索可能跳过重排。需要模型一直驻留时，把 `shared.embedding.default.residency` 与 `patchouli.retrieval.reranker.residency` 设为 `resident`（[配置](../system/configuration.md)）。

后端首次启动时生成管理凭据 `configs/management.token`（已被 `.gitignore` 排除）。`/api/` 下除对话导入之外的接口都要求它，前端会自动带上（第 4.4 节）；在终端中直接调用时需要自己带上，否则返回 401：

```bash
curl -H "Authorization: Bearer $(cat configs/management.token)" \
  http://127.0.0.1:8769/api/v1/memories
```

删除这个文件后重启后端会生成新的凭据，开发模式下的 Vite 不需要重启。外部 harness 的插件只调用 `/mcp` 与对话导入，不需要管理凭据。管理凭据只防误用：以同一系统用户运行的程序能读到这个文件（[认证与访问登记](../workspace/authentication.md#8-已知限制)）。

### 4.4 启动前端

在另一个终端：

```text
cd frontend
npm ci
npm run dev
```

打开 `http://127.0.0.1:5173`。Vite 将相对 `/api` 请求和 WebSocket 代理到本机的后端，端口取 `.hivememory/dev.env` 中的 `HIVEMEMORY_BACKEND_PORT`，缺省 `8769`；转发时从 `configs/management.token` 读出管理凭据并附上；Vite 先于后端启动时，后端生成凭据之后的请求即可通过。

### 4.5 用脚本管理本机服务（WSL/Linux）

`scripts/hivememory-dev.sh` 在 WSL/Linux 上管理 Qdrant、后端与前端三个进程，Qdrant 使用本机的可执行文件，不需要 Docker。首次使用前复制配置模板，并把 `QDRANT_BIN` 改为本机 Qdrant 可执行文件的路径：

```bash
cp scripts/hivememory-dev.env.example .hivememory/dev.env
```

脚本需要 `uv`、`curl` 与 `setsid`；前端由 nvm 提供的 Node 运行（版本见 `HIVEMEMORY_NODE_VERSION`）。

脚本有两种模式，共用同一组进程与端口：

| 命令 | 运行的服务 | 后端 | 前端 |
|:---|:---|:---|:---|
| `start [all\|qdrant\|backend\|frontend]` | 全部，或只启动指定的一个 | 开发模式：默认随代码改动自动重载 | Vite（`5173`） |
| `serve [--build]` | Qdrant 与后端 | 不重载，单进程，与 Docker 镜像中的运行方式相同 | 由后端在 `8769` 提供 `frontend/dist` 的构建产物 |

- `serve` 适合长期运行，例如让外部 harness 的插件持续导入对话：自动重载会在每次代码改动时重启后端；已经确认的每一轮都写在话题时间线里，重启之后重发的同一轮按交互标识认出，不会再收下一次。`serve --build` 先构建前端再启动；不加 `--build` 时使用已有的构建产物，它可能早于当前代码。
- 开发模式下，在 `.hivememory/dev.env` 中设置 `HIVEMEMORY_BACKEND_RELOAD=0` 可以关闭自动重载。
- `stop` 与 `restart` 同样接受服务名，缺省为全部；`restart` 保持后端原来的模式。`status` 显示各服务的状态与后端的模式，`logs [服务]` 查看日志（位于 `.hivememory/logs`）。
- 后端自己写 `backend.log`，每天零点后改名为 `backend.log.YYYY-MM-DD` 并另起当天的文件，归档不自动清理；`logs backend` 跟随当天的文件。后端在日志配置生效之前的输出（如导入错误与自动重载的提示）写入 `backend.stdout.log`，启动失败时脚本会把两份日志的末尾一并打印出来。
- 后端另写 `runtime-events.jsonl`，每行一个运行时事件，切分方式与 `backend.log` 相同。排查一个任务、进程或话题时，用 `python scripts/runtime_event_timeline.py task_id=<ID> .hivememory/logs/runtime-events.jsonl*` 按写入顺序列出它的事件（也可用 `process_id`、`topic_id`、`trace_id` 或 `agent_run_id`）。
- 停止后端时最多等待 60 秒才强制结束，可用 `HIVEMEMORY_BACKEND_STOP_TIMEOUT` 调整。话题时间线保存在 `.hivememory/topics` 下，每个 Workspace 一个目录；关闭时先等已经交给话题线程的读写做完，再关闭各个话题库；下次启动后第一次访问某个 Workspace 时读回它的近期话题池、照常续写，因此正常关闭通常几秒内完成。连接器已得到确认的轮次已经写进话题时间线，提前强制结束不影响它们。
- 旧版本关闭时留下的话题池快照 `.hivememory/topic_pool.json` 不再读取，可以删除。
- `.hivememory/topics` 下直接留有旧版本按话题保存的日志（`.jsonl` 文件）时，后端拒绝启动，报告这个目录，不读取、移动或改写这些文件（第 4.8 节）。
- 同一时间只运行一个后端：后端已以另一种模式运行时，脚本拒绝启动并提示先执行 `stop backend`；`8769` 上已有不由脚本启动的后端时同样拒绝。启动失败时只停止本次启动的服务，之前已在运行的服务不受影响。
- 脚本只停止自己启动的进程；它发现 Qdrant 已在脚本之外运行时直接复用，`stop` 不会停止它。

### 4.6 用脚本管理本机服务（Windows）

`scripts\hivememory-dev.ps1` 在 Windows 上管理 Qdrant 与后端，不需要 Docker 或 WSL。首次使用前同样复制配置模板，把 `QDRANT_BIN` 设为 `qdrant.exe` 的绝对路径；Windows 脚本不展开 `$HOME` 之类的变量：

```text
Copy-Item scripts\hivememory-dev.env.example .hivememory\dev.env
```

以 `powershell -File scripts\hivememory-dev.ps1 <命令>` 运行：

| 命令 | 作用 |
|:---|:---|
| `serve [-Build]` | Qdrant 在后台运行，后端在前台运行：不重载，由后端提供 `frontend\dist`；`-Build` 先构建前端 |
| `dev` | 同上，但后端随代码改动重载；另开终端运行 `cd frontend; npm run dev` |
| `status` | Qdrant、后端与 Vite 是否就绪 |
| `stop-qdrant` | 结束本脚本启动的 Qdrant |

- 后端在前台运行，按 Ctrl+C 停止，等它保存完还没执行的生成工作后自己退出。Windows 上不能向另一个进程发送正常关闭的信号，所以脚本从不结束后端。
- Qdrant 在隐藏的控制台中运行，后端停止后仍在运行。`stop-qdrant` 直接结束它；Qdrant 先写 WAL 再确认写入，下次启动能够恢复。
- 端口读自 `.hivememory\dev.env` 的 `HIVEMEMORY_BACKEND_PORT`、`QDRANT_HTTP_PORT` 与 `QDRANT_GRPC_PORT`，缺省 `8769`、`6333`、`6334`；脚本把 Qdrant 的端口以环境变量交给后端。日志在 `.hivememory\logs`。

### 4.7 与桌面安装版同时开发

日常使用 HiveMemory 的是[桌面安装版](./desktop-client.md)：日常数据在安装版的数据根中，外部 harness 的插件都连它的 `8769`。checkout 只作开发实例，用自己的端口与数据，两者可以同时运行，开发时日常记忆照常回流。新代码要进入日常使用时，打包后覆盖安装（[桌面客户端](../frontend/desktop-client.md#8-打包与升级)）。

1. 在 `.hivememory\dev.env` 中给开发实例另一组端口。Windows 开发脚本、Vite 与用 checkout 运行的桌面端（`desktop` 目录的 `npm start`）都读这三个值：

   ```text
   HIVEMEMORY_BACKEND_PORT="8779"
   QDRANT_HTTP_PORT="6343"
   QDRANT_GRPC_PORT="6344"
   ```

2. 开发实例的数据在 checkout，可以随时清空。需要日常的数据时，先从托盘退出安装版，让它的 Qdrant 停下，再把安装版数据根中的 `.hivememory\qdrant` 复制到 checkout 的同一位置。
3. 开发实例不代为安装插件，插件页显示“不能代为安装”：代为安装会把 harness 改指到 checkout，并用开发实例的凭据覆盖用户环境变量中日常的凭据。开发实例的外部接入写在 checkout 的个人登记文件 `configs\system_principals.yaml` 中，以 `credential_env` 声明凭据所在的环境变量，凭据的值写在 checkout 的 `.env`（[认证与访问登记](../workspace/authentication.md)）。

让单个 harness 连开发实例，不动日常的绑定：

- **测后端的改动**：用日常已经安装的插件，只在这个 harness 进程的环境中设置 `HIVEMEMORY_URL`（例如 `http://127.0.0.1:8779`）与 `HIVEMEMORY_<HARNESS>_TOKEN`，例如在 PowerShell 中先 `$env:HIVEMEMORY_URL = "http://127.0.0.1:8779"`，再从这个终端启动 harness。不要写用户环境变量。
- **测插件代码本身**：加载 checkout 中的插件，地址与凭据同样只设在进程环境中。pi 与 dsh 的做法按它们命令行的说明整理，没有逐一实测。

  | harness | 做法 |
  |:---|:---|
  | Claude Code | `claude --plugin-dir <checkout>\integrations\hivememory`：只在这次会话加载，替换已安装的同名插件 |
  | Codex | 把 `CODEX_HOME` 设为一个单独的目录，在其中添加本地 marketplace 并安装插件。这个目录里没有日常的登录信息，要重新登录或复制 `auth.json`；hook 也要在其中重新信任 |
  | pi | `pi -ne -e <checkout>\integrations\hivememory\node\pi\index.js`：不加载已安装的扩展，只加载 checkout 中的这一个 |
  | dsh | 用单独的 profile：`dsh <profile> --from-default-profile tui` 建立，`dsh plugin --profile <profile> add <checkout>\integrations\hivememory` 安装插件，再以 `dsh <profile>` 启动 |

### 4.8 记忆系统重设计开发线上的版本

在 `dev/memory-redesign` 开发线上，无须启动 Qdrant 就能管理和使用 Agent Profile。直接修改 [Profile 文件](../patchouli/memory-library.md#15-agent-profile人偶图纸)，下次按别名解析时即可读到修改。启动不会把旧版 Qdrant 或冷归档中的记忆自动导入 SQLite。

话题接收与历史阅读独立运行。Controller 的对话与外部 harness 导入的每一轮都写进话题时间线，话题路由、话题池与新话题的命名照常进行；Agent 可以凭话题句柄读话题的历史（打开、浏览节选、展开原文与单读事件，[Patchouli](../patchouli/README.md#读者凭话题句柄阅读历史)）。中期记忆、记忆生成、话题的沉淀，以及 Controller 的预检索都没有装配，后端不连接 Qdrant 也能启动。短期记忆可以用 `patchouli.short_term.enabled` 启用（默认关闭）：配置了 `patchouli.llm` 时，感知每 30 秒检查话题新增的交互，按积量与停顿划出整轮范围，由短期记忆依次写成进展，第一次检查会为已有话题的全部历史缺口调用模型（[短期记忆](../architecture/short-term-memory.md#43-写进展记录)）。写成的进展在管理页的话题池中可见：列表标出条数并以末条作副标题，选中的话题列出全部进展与还没有整理的轮次；没有配置模型时已写成的进展照常可读，短期记忆停用时这几处不显示进展。开发线上的 Patchouli 装配了哪些能力见 [Patchouli](../patchouli/README.md)。主线上的版本不受影响。

**调用时报错的能力**。下面这些能力的代码仍在，但没有装配，调用时返回错误，而不是空结果：

- 记忆的检索、读取、写入与更新：Agent 的 MTP 操作与外部 harness 的四个 MCP 工具报错，只有读话题（`topic:<话题 id>` 及其读法、`topic:current`）照常。存储固定报告为不可用，Agent 的提示词因此带有离线提示，说明已知的话题仍可以读取，一般不会发出其他记忆操作；发出时这次操作报错，这一轮照常完成并交回。写入要先为这一轮确定话题，约 3.5 秒后才报错，这一轮可能已经因此建立了新话题；
- Controller 不预检索，对话不带记忆上下文；
- 管理页的记忆列表、搜索与增删改，记忆任务的查看与控制，话题的手动沉淀与删除；
- 模型的预热与就绪检查：后端启动时的后台预热失败，`/health/ready` 返回服务器错误，`/health` 照常；
- 依赖记忆生成的评测：HaluMem、MERIT 与历史会话导入的 `--generate`。

**与日常实例隔离**。

- 日常使用继续运行主线上的版本，不要用开发线上的版本打开日常的数据根。开发实例从空的话题库开始。
- 开发线上的话题索引格式为 3（每轮多记一个估算 token 数）：已有的开发实例升级后，每个话题库第一次打开时从原始记录重建索引，话题池从空开始；回退到上一个版本时同样重建一次。
- `.hivememory/topics` 下直接留有旧版本的话题日志（`.jsonl` 文件）时，后端拒绝启动。按第 4.7 节从日常数据根复制数据时，不要复制这个目录。
- 开发实例与日常实例不能共用连接器的状态目录。连接器在状态目录中按会话记下哪些轮次已经得到确认，一端确认过的轮次不会再交给另一端。让 harness 连开发实例时，除了第 4.7 节的地址与凭据，还要在这个 harness 进程的环境中把 `HIVEMEMORY_CONNECTOR_STATE_DIR` 设为单独的目录，各个 harness 的连接器都读这个变量。

## 5. 端口与进程对照

| 端口 | 开发模式 | 脚本的 `serve` 模式 | Docker 模式 |
|:---:|:---|:---|:---|
| `5173` | Vite 前端 | 未使用 | 未使用 |
| `8769` | 后端 | FastAPI + 构建后的前端 | 未暴露 |
| `8000` | 未使用 | 未使用 | FastAPI + 构建后的前端 |
| `6333` | Qdrant HTTP | Qdrant HTTP | Qdrant HTTP |
| `6334` | Qdrant gRPC | Qdrant gRPC | Qdrant gRPC |

桌面安装版固定使用 `8769`、`6333`、`6334`。开发实例与它同时运行时，按第 4.7 节在 `dev.env` 中换用另一组，例如 `8779`、`6343`、`6344`。

## 6. 健康检查的含义

- `GET /health`：进程能够响应 HTTP，并返回与 Python 包和 OpenAPI 一致的代码版本；该字段不替代 Git tag 的发布状态；
- `GET /health/ready`：Patchouli 的 Embedding 与可选 Reranker 已完成加载；未完成时返回 503；记忆系统重设计开发线上的版本不装配这些模型，这项检查返回服务器错误（第 4.8 节）；
- Docker `hivememory-app` healthcheck 只调用 `/health`；部署脚本若要求“可以接收完整模型请求”，应另外检查 `/health/ready`。

## 7. 开发验证

后端默认测试集：

```text
pytest
```

它按 `pyproject.toml` 默认排除 `live_llm`、`e2e` 和 `slow`。前端检查：

```text
cd frontend
npm run lint
npm run build
```

前端当前没有独立自动化组件测试；lint 与 production build 是主要静态门槛。

## 8. 最小验收清单

- [ ] 所选运行模式的进程或容器都在运行；
- [ ] Qdrant ready；
- [ ] `/health` 返回成功；
- [ ] `/health/ready` 最终返回 `ready`；
- [ ] 默认模型对应 Provider 已配置有效 API key；
- [ ] 开发模式可打开 `5173`，Docker 模式可打开 `8000`；
- [ ] Chat 请求能够收到 SSE 终态，而不只是打开静态页面；
- [ ] 前端没有以 debug 模式（`VITE_DEBUG=true`）运行，页面中的 Memory、Agent 和 Settings 数据来自真实后端而不是 mock fallback。

遇到问题时见[故障排查](./troubleshooting.md)。

## 9. 接入外部 harness

服务运行起来之后，可以把外部 harness 以插件接入 HiveMemory：对话回流把每一轮已经结束的对话导入 HiveMemory，记忆工具让 harness 中的 agent 检索、读取、写入与更新记忆。新部署不连接任何 harness；HiveMemory 在 Windows 上运行时，在设置页的“插件”页为 harness 安装插件，HiveMemory 代为运行 harness 的插件命令、登记接入并交付凭据。每个 harness 的安装、确认与排查各有一份手册：

- [接入 Claude Code](./claude-code-plugin.md)：插件 `hivememory-connector`（`integrations/hivememory/`），接入身份 `harness:claude-code`；
- [接入 Codex](./codex-plugin.md)：同一个插件目录中的 Codex 插件，接入身份 `harness:codex`，只支持 Codex 与 HiveMemory 都在 Windows 上原生运行；
- [接入 pi](./pi-plugin.md)：同一个插件目录作为 pi 包安装的扩展，接入身份 `harness:pi`，只支持 pi 与 HiveMemory 都在 Windows 上原生运行；
- [接入 DeepSeek Harness](./deepseek-harness-plugin.md)：同一个插件目录链接安装到 dsh 桌面端，接入身份 `harness:dsh`；命令行版与不在 Windows 上运行的 HiveMemory 按手册手动安装。

长期接入时，本地开发路径建议用脚本的 `serve` 模式运行后端（第 4.5 节）。
