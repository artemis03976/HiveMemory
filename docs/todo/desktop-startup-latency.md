---
title: 桌面端启动慢：覆盖安装后的首次启动重新编译全部字节码
status: todo
owner: project
scope: desktop-backend-startup-latency-bytecode-recompile-after-install
code_paths:
  - desktop/src/layout.js
  - desktop/scripts/package.mjs
  - desktop/src/services.js
  - src/hivememory/server/__main__.py
  - src/hivememory/server/app.py
  - src/hivememory/infrastructure/llm/litellm_service.py
related_docs:
  - docs/frontend/desktop-client.md
  - docs/ideas/lightweight-footprint.md
last_reviewed: 2026-12-11
---

# 桌面端启动慢：覆盖安装后的首次启动重新编译全部字节码

桌面端从打开到页面可用（推理模型就绪）要 8～34 秒，时间几乎都花在后端进程导入 Python 模块上；后端装配系统与 Patchouli 启动合计只占约 1 秒，也没有随记忆增多而变长。覆盖安装之后的第一次启动最慢：安装把源码的修改时间换成安装时刻，数据根中的字节码缓存全部失效，约 3,560 个模块要重新编译并写回。

## 问题与证据

### 各段耗时（日志实测）

取 owner 日常实例 `<数据根>\.hivememory\logs` 中 2026-11-12 至 12-10 的 31 次启动，对齐 `desktop.log`（UTC）与 `backend.stdout.log`（本机时间，UTC−6）。模型就绪的时刻取“推理模型预热结束”那行日志：预热把两个模型各加载一次后，`/health/ready` 报 `models_ready`。

| 段 | 这段在做什么 | 实测 |
|:---|:---|:---|
| 打开桌面端 → 启动后端 | Electron 启动、检查端口、启动 Qdrant 并等它就绪 | 0.7～1.8 s，其中 Qdrant 0.6～1.2 s |
| 启动后端 → “正在初始化 HiveMemorySystem” | 解释器启动，入口读入管理凭据，导入应用模块及全部依赖；进入 lifespan 后读配置、设置日志、构造 MCP 服务。日志配置在这之后才生效，这一段没有更细的时间戳 | 9 次 4.4～8.5 s，22 次 13.7～27.0 s |
| “正在初始化” → 系统装配完成 | 装配各子系统，其中构造 Qdrant 异步客户端 0.4～1.1 s | 0.5～1.1 s |
| 装配完成 → uvicorn 报告启动完成 | Patchouli 启动（存储就绪、读回话题池、交互提交队列、读回任务历史、生成队列、重新沉淀退役话题、读回保存的生成工作）、写插件 skill、写入预设 Agent | 0.1～0.4 s；版本号变化的三次 1.0～1.7 s |
| → 桌面端看到 `/health` | 桌面端每 500 ms 轮询一次 | 0.5～1.7 s |
| → 模型就绪 | 后台依次加载嵌入模型与重排模型，预热共 1.9～4.9 s | 桌面端看到 `/health` 后再等 0.5～3.7 s |
| **打开桌面端 → 模型就绪** | | 快的 9 次 8.0～15.8 s，慢的 22 次 18.4～33.9 s |

装配与 Patchouli 启动两段在这 31 次启动中没有随时间变长，其间日常库的记忆持续增加，现在 1,000 多条；读回话题池约 0.05 s。

### 慢的那组：覆盖安装后的第一次启动

安装版以 `PYTHONPYCACHEPREFIX` 把字节码缓存写到 `<数据根>\.hivememory\pycache`（[`layout.js`](../../desktop/src/layout.js)），安装包不带 `.pyc`：[`package.mjs`](../../desktop/scripts/package.mjs) 不编译，复制后端源码时还滤掉 `__pycache__`。解释器按源码的修改时间与大小判断缓存是否有效；安装程序解压出的后端源码与随包 Python 的修改时间都是安装时刻（12-10 那次安装后为 09:37:13～26），所以每次覆盖安装之后缓存全部失效，第一次启动重新编译并写回所有导入到的模块。

- **确证**：12-10 09:37 的启动紧跟一次覆盖安装，缓存目录 3,584 个 `.pyc` 中 3,562 个创建于 09:37:36～09:37:54，正是启动后端（09:37:36）到“正在初始化”（09:37:55）之间，这一段耗时 18.9 s。
- **其余慢启动中有安装证据的 11 次**：
  - 首次安装：11-12 14:51；
  - `desktop.log` 中版本号变化：11-21 19:59（0.8.0）、11-28 21:30（0.8.1）、12-06 16:21（0.8.2）；
  - 仓库 `desktop\dist` 中安装包的修改时间（13:47、10:54）紧挨着一次“退出、一两分钟后重开”：12-06 13:53、12-09 11:02；
  - 推断：缓存目录里残留 7 个后来已删除的模块的 `.pyc`，写入时间分别落在 11-12 23:37、11-17 23:38、11-23 17:44、11-27 09:41、11-29 17:52 这几次启动之内，说明这几次启动重新编译过模块。
- 快的 9 次都找不到安装的迹象。其余 10 次慢启动是否紧跟安装已无从核对：缓存已被后来的安装覆盖，旧的安装包也已被覆盖。

两组“启动后端 → 正在初始化”的中位数约 6 s 与 17 s：每次覆盖安装让下一次启动多花约 11 s。

### 本机开发环境中的对照（实测）

在仓库 checkout 的 venv 中，以独立的空字节码目录（`PYTHONPYCACHEPREFIX`）在新的解释器里运行 `python -c "import hivememory.server.app"`，每种状态 3 次，写出约 3,500 个 `.pyc`：

| 字节码缓存 | 耗时 |
|:---|:---|
| 已有缓存，litellm 不联网（`LITELLM_LOCAL_MODEL_COST_MAP=True`） | 4.6 s |
| 已有缓存（缺省，litellm 导入时联网） | 5.6～7.7 s |
| 没有缓存，也不写缓存（只编译） | 8.6～9.5 s |
| 没有缓存，编译并写回（覆盖安装后的第一次启动） | 16.8～17.7 s |

日常实例两组的耗时分别与“已有缓存”和“编译并写回”两行吻合。写回约 3,500 个文件比编译本身还多花约 8 s；推测与实时防护扫描新建的文件有关（[轻量化](../ideas/lightweight-footprint.md)第 2 节记录过安装时的文件操作受实时防护影响），没有单独验证。

### 每次启动都有的联网请求（代码核对与实测）

随包的 litellm 1.102.0 在导入时同步请求 GitHub 上的模型价格表：首次尝试超时 5 s，失败时改用随包的表，并在后台线程重试；设置 `LITELLM_LOCAL_MODEL_COST_MAP=True` 时只用随包的表。上表中这个请求让每次导入多 1.0～3.1 s。日常实例的日志中没有拉取失败的告警。`src/hivememory` 没有直接读取 litellm 的价格表。

### 导入了哪些模块

12-10 那次写回的 3,562 个 `.pyc`：HiveMemory 自己 473 个，标准库 216 个，第三方约 2,870 个；其中 openai 824 个、litellm 812 个，两者合计占全部的 46%。

## 影响范围

- 每次覆盖安装之后的第一次启动多花约 11 s，启动页停留 18～34 s。owner 更新日常实例频繁（四周内至少 12 次安装），因此常遇到；普通用户只在升级后遇到一次。
- 不安装的启动到模型就绪仍要 8～16 s：导入这些依赖本身约 4.6 s，litellm 联网 1～3 s，模型预热 2～5 s。
- 离桌面端等待后端的 120 秒上限（[`services.js`](../../desktop/src/services.js)）还很远：启动后端到能响应 `/health` 最长实测 29.2 s。

## 可能的处理（候选，未决定）

最简的两项，互不依赖，由 owner 选择：

1. **安装包带上编译好的字节码**：打包时对随包 Python 的 `Lib`（含 site-packages）与后端源码运行 `compileall`，校验方式用不依赖修改时间的 `checked-hash`；安装版不再设置 `PYTHONPYCACHEPREFIX`，因为设了前缀时解释器不读源码树中的 `__pycache__`。预期覆盖安装后的第一次启动与不安装的启动一样快。代价是撤回[轻量化](../ideas/lightweight-footprint.md)第 4.1 节已实施的“字节码缓存不写进安装目录”：安装目录多出数千个 `.pyc`（按随包的 8,459 个 `.py` 全部编译），安装包与覆盖安装的文件操作随之增加，编译的代价从启动移到安装。
2. **litellm 不联网取价格表**：在 [`litellm_service.py`](../../src/hivememory/infrastructure/llm/litellm_service.py) 导入 litellm 之前，与 `LITELLM_MODE` 一起设置 `LITELLM_LOCAL_MODEL_COST_MAP=True`。每次启动少 1～3 s，启动不再依赖外网。需要确认 litellm 内部按价格表做的判断对所用模型不变，例如判断模型不支持某个参数（HiveMemory 的 JSON 模式回退依赖它抛出的 `UnsupportedParamsError`）。

暂不处理：

- 导入本身约 4.6 s 的下限：litellm 与 openai 占导入模块的 46%，减少它们属于[轻量化](../ideas/lightweight-footprint.md)第 4.3 节替换 litellm 的方向；
- 推理模型预热（1.9～4.9 s，桌面端等它完成才加载页面）、构造 Qdrant 异步客户端（0.4～1.1 s），以及 Qdrant 就绪与后端导入先后进行（0.6～1.2 s）；
- 桌面端 120 秒的等待上限不改。

## 完成条件

- 按本 Todo 的方法计量一次真实的覆盖安装之后的第一次启动：启动后端到“正在初始化 HiveMemorySystem”的耗时落在不安装的启动的区间内（本机 4.4～8.5 s）；
- 采用第 1 项时，记录覆盖安装耗时与安装后文件数的前后对比，owner 认可；[桌面客户端](../frontend/desktop-client.md)中关于字节码缓存的描述（第 2、5 节）与[轻量化](../ideas/lightweight-footprint.md)第 4.1 节的对应条目按最终做法更新；
- 采用第 2 项时，导入不再联网，LLM 服务的测试通过，JSON 模式回退的行为不变。

## 追踪

- 2026-12-11：owner 反映日常实例启动慢，要求作为单独一项优化登记。未排期，未绑定 Issue。
