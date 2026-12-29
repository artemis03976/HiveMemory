---
title: System Configuration and Registries
status: current
owner: system
scope: configuration-loading-and-global-registries
code_paths:
  - src/hivememory/config/
  - src/hivememory/system/provider_registry.py
  - src/hivememory/system/model_registry.py
  - src/hivememory/system/running_config.py
  - src/hivememory/server/routers/config.py
  - src/hivememory/server/logging_setup.py
  - configs/config.yaml
  - configs/models.example.yaml
  - configs/system_principals.yaml
  - configs/workspace_actors.yaml
  - configs/.env.example
  - src/hivememory/infrastructure/llm/litellm_service.py
related_contracts:
  - docs/architecture/boundaries.md
  - docs/contracts/subsystem-contracts.md
related_docs:
  - docs/workspace/README.md
  - docs/system/import-bus.md
last_reviewed: 2026-12-29
---

# System 配置与注册表

配置是 System 的装配输入，不是另一套运行时控制 API。它需要同时满足两个现实：开发者希望通过 YAML 和环境变量管理整套服务，子系统又必须拥有自己那部分语义和默认值。当前做法是由 `HiveMemoryConfig` 统一加载和校验，再把各配置段注入对应宿主；System 不在请求路径里重新解释 Gateway、Patchouli 或 Alice 的内部配置。

配置模型集中在顶层 `config` 包（依赖层级最低，只依赖 pydantic、core 常量与 i18n），按子系统和高聚合组件分段：`config.shared`、`config.patchouli`、`config.gateway`、`config.alice`、`config.memory_compiler`、`config.attachments`、`config.workspace`、`config.runtime`、`config.import_bus`、`config.access`；根配置 `HiveMemoryConfig` 与加载函数位于 `config.app`。使用规则：

- `config.app` 只供组合根（`system`）与入口（`server`、脚本）使用，由分层测试守护；
- 组件只导入并接收自己的配置段，不持有根配置，也不自行调用 `load_app_config()`；子系统宿主的构造参数是对应配置段（例如 `PatchouliSystem(config=PatchouliConfig, global_bus=...)`），由组合根从根配置中取出注入；
- 基础设施工厂函数（Embedding、Rerank 等）要求调用方显式传入配置，缺失时抛 `ValueError`，不回退读取全局配置；LLM 服务不接收配置，组件 LLM 配置由组合根转换为每次调用的请求参数（第 3 节）。

## 1. 配置树

`HiveMemoryConfig` 当前包含：

| 区域 | 模块 | 主要内容 | 责任边界 |
|:---|:---|:---|:---|
| `system` / `logging` / `i18n` | `config.app` | server 自身的 principal 标识 `server_principal_id`、旧版本写入预设 Agent 时留下的标记文件的路径 `preset_agent_profiles_marker`（默认 `.hivememory/preset_agent_profiles_seeded`，相对工作目录；现在不再写入，只在删除记忆数据时一并删除）、插件服务记下各 harness 安装版本的文件 `plugin_install_record`（默认 `.hivememory/plugin_installs.json`，相对工作目录）、是否代为安装插件 `plugin_installation_enabled`（默认关闭，只有桌面安装版以环境变量打开）；日志级别、格式、控制台与文件输出及 WebSocket 日志广播（第 4 节）；默认语言 | System / 全局文本解析 |
| `scheduler` / `runtime_events` | `config.runtime` | tick、关闭等待、周期任务开关与间隔、事件缓冲与订阅队列。Patchouli 目前只注册进展的周期检查 | 共享运行时设施 |
| `shared` | `config.shared` | 默认 embedding 模型 | 共享模型能力 |
| `gateway` | `config.gateway` | 模型选择与生成参数（`llm`）、interceptor、commands、workflow、topic router、query analysis | Gateway |
| `import_bus` | `config.import_bus` | 导入请求体上限、提交后等待应用的时限 | System Import Bus |
| `memory_compiler` | `config.memory_compiler` | 编译策略 | MemoryCompiler 所有者；由组合根注入 workspace 任务进程（检索结果编译）与 Alice（MTP 输出编译） |
| `attachment_parser` / `attachment_compiler` | `config.attachments` | 附件解析资源限制；附件编译预算 | 附件解析器 / AttachmentCompiler；`attachment_compiler` 由组合根注入 workspace 任务进程 |
| `workspace` | `config.workspace` | 读取视图的原子缓存容量、会话容量、任务进程关闭等待与写入句柄登记 | workspace |
| `patchouli` / `alice` | `config.patchouli` / `config.alice` | [Patchouli 开关与存储位置](#patchouli)、模型选择、Alice 执行与 MTP 配置 | 各子系统 |

访问登记不在 `HiveMemoryConfig` 中，见下文“访问登记文件”。System 只直接拥有顶层设施、接入登记和 Import Bus 配置；Gateway 的 workflow timeout、Patchouli 的进展规划 和 Alice 的 MTP 权限仍由各自所有者解释。当前没有用于创建、切换或复制 Workspace 的配置项；默认 `main_workspace` 由入口按用户身份解析，Workspace 资源边界和 AssetStore 生命周期见 [Workspace](../workspace/README.md)。

`import_bus`（`ImportBusConfig`）只有两项：`max_request_bytes`（默认 8 MiB，即 `8388608`，大于 0）是单次导入请求体的字节上限，超出以 413 拒绝；`apply_wait_seconds`（默认 30，大于 0）是提交后等待交互应用完成的时限，超时以可重试的 503 交回。Import Bus 的 Gateway 请求时限与最近轮数沿用 Gateway 配置段。随仓库发布的 `configs/config.yaml` 不含该段，按默认值运行，语义见 [Import Bus](./import-bus.md#7-配置)。

升级注意（Import Bus）：`passive_ingress` 配置段与 `scheduler.tasks` 的 `observer_idle_flush_interval_seconds`、`observer_idle_flush_timeout_seconds`、`enable_observer_idle_flush` 三项已删除，需要从配置中移除：配置文件中残留 `passive_ingress` 段时加载失败（第 2 节），残留的三项调度器键由 `scheduler.tasks` 拒绝未知键而失败。新增的 `import_bus` 段与 `patchouli.generation.transcript` 都有默认值，不需要补写。

会话配置为 `workspace.sessions.max_sessions_per_workspace=128` 与 `max_turns_per_session=512`，均要求至少 1。达到上限时显式拒绝创建或进程认领，不清理历史。`gateway.context_preparation.session_turn_limit=3` 控制 Gateway 的近期会话轮数（至少 1；任务进程从会话轮次截取，Import Bus 从请求的 `recent_turns` 截取）；Alice 始终接收全量原文，自行按 `alice.compaction` 构建预算受限的视图，不受该项与 Topic 的 `context_block_limit` 影响。`workspace.process.shutdown_wait_seconds=10`（至少 0）是 System 关闭时以 `system_shutdown` 停止在途任务进程后、等待进程 task 结束的上限，超时后硬取消进程 task 并等待它收尾。

写入句柄登记由 `workspace.write_intents` 配置：`record_file`（默认 `.hivememory/write_intents.json`，相对工作目录）是正常关闭时写盘、启动时读回的文件，`retention_days`（默认 7，至少 1）是句柄自登记起保留的天数（[读取视图与写入意图](../workspace/read-view-and-write-intents.md#31-写盘读回与保留期)）。

会话升级后 `session_id` 实际绑定资源；缺省仍自动新建。SSE 首个事件回传会话 ID，done 以 `topic_id` 标注本轮材料归属；`topic_info` 与 `pool_topics` 已删除。Interaction codec 5 增加 `outcome`，旧版本不重放；会话仅在内存中，后端重启后前端需重新新建。

升级注意（语言设置改名）：`i18n.default_language` 改名为 `i18n.language`，类型收紧为 `zh` 或 `en`；个人覆盖文件或环境变量中留有旧键时启动失败，错误指出新键。Agent 图纸不再携带语言，存量图纸中的 `language` 键在读取时忽略。

升级注意（配置未知键）：各配置段改为拒绝未知键，存量 YAML 或 `HIVEMEMORY__*` 环境变量中写错的键会让启动失败。同时删除了从未生效的键：`i18n.fallback_language`、`i18n.supported_languages`、`shared.embedding.*.device`、`shared.embedding.*.batch_size`、`normalize_embeddings`、`dimension`（集合向量维度由嵌入模型决定）、`patchouli.storage.deployment`、`data_dir`、`binary_path`（及旧环境变量 `QDRANT__DEPLOYMENT`、`QDRANT__DATA_DIR`、`QDRANT__BINARY_PATH`）、`patchouli.perception.scan_interval_seconds`（扫描间隔由 `scheduler.tasks.perception_scan_interval_seconds` 决定）、`alice.koakuma.execution_timeout_seconds`、`tool_cache_size` 与 `gateway.commands.unknown_command_policy`，需要从配置中移除。示例配置中位置写错的 `patchouli.perception.engine.idle_timeout_seconds` 已移到 `patchouli.perception.idle_timeout_seconds`（此前该值被忽略、按默认 900 秒运行），残留的 `gateway.analyzer` 段已删除。

### Patchouli

`patchouli` 下的七个开关都默认关闭，修改后重启生效。启用一项业务不会连带开启其他开关。哪些组合可以独立运行、哪些缺少依赖会在装配时报错，见 [Patchouli 装配](../patchouli/README.md#配置决定装配哪些业务)。

| 开关（相对 `patchouli`） | 存储位置（相对 `patchouli.memory_library`） | 默认值（相对工作目录） |
| --- | --- | --- |
| `agent_profiles.enabled` | `agent_profiles.root_dir` | `.hivememory/agent_profiles` |
| `topics.enabled` | `topics.root_dir` | `.hivememory/memory_library/topics` |
| `short_term.enabled` | `short_term.db_path` | `.hivememory/memory_library/short_term/progress.db` |
| `mid_term.enabled` | `mid_term.db_path` | `.hivememory/memory_library/mid_term/memories.db` |

话题库独占目录，不读写旧目录 `.hivememory/topics`。短期库和中期库的数据库及其 SQLite 伴随文件（`-journal`、`-wal`、`-shm`）不能放在话题目录里，两组文件也不能重名。即使某个库未启用，配置加载时仍会检查路径。

其余三个开关使用已有的库。

- `mid_term.index_enabled` 启用[中期检索索引](../patchouli/memory-library.md#中期记录与检索索引)，使用 `patchouli.storage` 指定的 Qdrant 和 `shared.embedding.default` 指定的嵌入配置。
- `perception.enabled` 启用[进展规划](../patchouli/perception.md)。同段下的 `progress_record_after_seconds` 默认 1800，`progress_record_after_tokens` 默认 32768，两项都必须大于 0。
- `short_term.generation_enabled` 启用[进展写作](../patchouli/generation.md)，由 `patchouli.llm` 选模型。`short_term.generation_timeout_seconds` 限制单次调用的时长，默认 60 秒，必须大于 0。

**自动加工可能产生模型调用费用。** 规划和写作同时启用时，`scheduler.tasks.enable_perception_scan` 默认开启，`scheduler.tasks.perception_scan_interval_seconds` 默认 30 秒，开启扫描时，间隔必须大于 0。扫描会处理已有话题中符合条件的未覆盖原文，一个长话题可能触发多次调用。只想手动使用时，将扫描开关设为 `false` 并重启。

旧配置里 `patchouli` 下的 `generation`、`retrieval`、`lifecycle` 和 `shutdown` 等配置段已删除，残留的键会导致加载失败。

升级注意（Agent Profile 的开关与位置）：根目录原来的键 `patchouli.agent_profiles.root_dir` 改为 `patchouli.memory_library.agent_profiles.root_dir`，个人覆盖或环境变量中仍写着旧键时启动失败，按新键改写。业务默认关闭，要使用已有的 Profile 文件需要把 `patchouli.agent_profiles.enabled` 设为 `true`。

升级注意（Agent Profile 移出记忆库）：Agent Profile 改为各自独立的文件，`workspace.cache.profile_capacity` 随 Profile 缓存删除，个人覆盖或 `HIVEMEMORY__*` 环境变量中仍写着它时启动失败，需要删除。中期库里已有的 Profile 原子不会自动转成文件：新版本把它们当作普通记忆，这些 Agent 不能执行，也不在 Agent 页中。一次性迁移脚本在换装之前、旧版本运行时把它们写成文件，日常库迁移后已删除（提交 `677baa51`）。

### 1.1 访问登记文件

两类访问登记各用一个 YAML 文件，对应各自的配置所有者，由 `config/access.py` 的 `load_access_registration()` 在组合根装配时装载，不经过 `HiveMemoryConfig`。生效文件是本机的个人配置，不受版本控制，仓库只发布同目录的 `*.example.yaml` 模板：

| 文件 | 顶层键 | 配置所有者 | 路径覆盖 |
|:---|:---|:---|:---|
| `configs/system_principals.yaml`（模板 `system_principals.example.yaml`） | `principals`：调用来源的接入登记 | System | `HIVEMEMORY_PRINCIPALS_PATH` |
| `configs/workspace_actors.yaml`（模板 `workspace_actors.example.yaml`） | `workspace_actors`：Workspace Actor 的准入与行为白名单 | workspace | `HIVEMEMORY_WORKSPACE_ACTORS_PATH` |

- 两个文件都拒绝未知字段；默认路径的生效文件缺失时从模板复制一份再装载，已有的生效文件不被模板覆盖，升级也不会改动它们；路径变量指定的文件不从模板生成，缺失或内容非法时装载失败。
- 两份登记都可以在运行时编辑，立即生效并写回生效的登记文件，写回时不保留注释，模板保持原样：外部来源在设置页的“插件”页安装插件时登记、卸载时删除，“接入与权限”中可以启停来源、调整可声明的 Agent 与各 Agent 的操作权限。运行中手工改过文件之后，运行时编辑被拒绝，重启装载之后再编辑（[认证与访问登记](../workspace/authentication.md#2-两类访问登记)第 2 节）。
- `system.server_principal_id`（默认 `hivememory:http-server`）是 server 的前端路由（管理、chat 与取消）经统一认证网关认证时使用的 principal，必须与 `system_principals.yaml` 中的登记一致；导入与 MCP 入口不使用它，以请求声明的 principal 认证。
- 系统自身的 principal `hivememory:system`（`local` adapter、`allow_system_actor: true`、不带凭据）不经配置项指定：它的标识是代码中的常量，任务进程的注册入口与 Import Bus 服务以它认证 (user, `system`)，取得执行系统阶段、导入与确定话题的 root 工作 actor（[认证与访问登记](../workspace/authentication.md#5-系统自身的-principal)）。登记文件缺少这一条时，chat 注册、对话导入与 MCP 写入、更新都以 403 `unknown_principal` 拒绝。
- `system_principals.yaml` 的每条登记另有 `allow_system_actor`（能否声明保留的 `system`，默认 `false`）、`allowed_agent_ids`（能声明哪些 Agent，默认不限定）与 `credential_env`（接入凭据所在的环境变量名）。一条登记要么只列外部 adapter（`mcp`、`import`），要么只列进程内 adapter（`http`、`local`），后者不能声明 `credential_env`，否则装载失败。外部来源的凭据来自 `credential_env` 指向的环境变量，或插件页安装插件时生成、保存在登记文件同目录 `principals.secrets.yaml`（不受版本控制）的生成凭据；环境变量按与其他配置相同的来源在启动时读取（进程环境变量优先，其次是 `.env` / `configs/.env`，去掉首尾空白），有值时优先于生成凭据。两者都没有时启动告警，该来源的认证一律以 `invalid_credential` 拒绝，HiveMemory 照常启动。登记模板只有 HiveMemory 自己的两个来源，不接入任何外部 harness。插件页安装插件时登记 `harness:claude-code`、`harness:dsh`、`harness:codex` 或 `harness:pi`，不声明 `credential_env`，初始只能声明插件的缺省 Agent（`claude_code`、`dsh`、`codex`、`pi`）；生成的凭据写进 harness 一侧读取的 Windows 用户环境变量 `HIVEMEMORY_CLAUDE_CODE_TOKEN`、`HIVEMEMORY_DSH_TOKEN`、`HIVEMEMORY_CODEX_TOKEN` 或 `HIVEMEMORY_PI_TOKEN`（[认证与访问登记](../workspace/authentication.md#2-两类访问登记)）。

`allowed_operations` 只接受六项 actor 操作：`memory.read`、`memory.search`、`memory.run`、`memory.write`、`memory.update`、`agent.call`，分别对应 MTP 的 READ、SEARCH、RUN（记忆目标，解析后一律以不可运行拒绝）、WRITE、UPDATE 与 CALL，互不隐含。默认用户级登记包含全部六项；内置 CALL Profile 同样要求 `agent.call`。chat 的系统阶段（Gateway、Profile 解析、附件租借、确定话题、交互提交）由系统执行、不检查执行 Agent 的白名单；预检索是执行 Agent 的检索操作，只在它持有 `memory.search` 时进行。白名单为空的 Agent 因此也能完成对话，只是没有预检索，也不能执行任何 MTP 资源操作。交互导入（`POST /api/v1/import/turns`）同样由系统执行，不检查参与 Agent 的白名单；插件页安装插件时，为插件的缺省 Agent 补一条 `memory.read`、`memory.search`、`memory.write` 与 `memory.update` 的精确记录（已有时不改动），供四个记忆工具逐次授权；导入与确定话题本身不读取白名单，写入与更新则先经白名单授权、通过后才确定话题；精确记录优先于用户级记录，这些 Agent 因此不继承 `memory.run` 与 `agent.call`（[Import Bus](./import-bus.md#41-认证与授权)、[MCP 记忆访问](../contracts/mcp.md)）。

访问登记的白名单是 Agent 操作权限的唯一来源：Agent Profile 不承载权限，`sys_*` 系统工具不设权限。白名单可以在设置页的“接入与权限”中编辑，也可以修改本文件后重启。

保留的 `system` 记录只登记准入，不得配置 `allowed_operations`：root 授权只要求 actor 是 `system`，不读取白名单。管理入口、chat 的系统阶段与 Import Bus 都以这条记录准入 `system`，用户级记录不覆盖它，因此用于对话、导入或 MCP 写入的 Workspace 都要为该用户单独登记 `system`，否则以 403 `actor_not_admitted` 拒绝。更早生成的生效登记中残留的 `hivememory:profile-injector` 已不再使用，留着不影响启动。

升级注意（能力层分为 root API 与 actor API）：旧名称 `resource.read`、`resource.search`、`profile.read`、`asset.acquire`、`interaction.submit`、`memory_intent.submit`、`task.observe` 与 `management.*` 已删除，配置中出现时装载失败并指出值与记录坐标；`system` 记录配置任何 operation 时同样装载失败。自定义过该文件的部署应改用新名称，并删除 `system` 记录上的 `allowed_operations`。旧 `memory_intent.submit` 拆为 `memory.write` 与 `memory.update`；RUN 的记忆目标改为需要 `memory.run`（不再借用 READ）。缺少对应操作时，MTP 权限拒绝沿用 `mtp.permission.verb_denied` 文案键，缺少 `agent.call` 时 CALL 以准备失败回填。

升级注意（Agent 操作白名单）：Agent Profile 的 `allowed_mtp_verbs` 与 `allowed_sys_tools` 已删除，前端也不再提供对应开关；Profile 迁成文件时这两个键被丢弃，文件的 frontmatter 中出现它们时这个文件不合格。曾依赖它们收窄动词的 Agent，现在按访问登记执行（默认用户级记录为全部六项）；需要收窄时，在本文件为该 Agent 增加精确记录。系统工具无法再按 Agent 限制。CALL 子 Agent 不再按被调用方 Profile 收窄，与父 Agent 的动词集合一致（去掉 CALL）。

升级注意（执行线程层）：CALL 派生的子 Agent 以目标 Agent 的身份运行，需要目标在同一 Workspace 有准入记录，并按目标自己的白名单授权。随仓库发布的默认登记以用户级记录覆盖该用户的全部 Agent，行为不受影响；只为个别 Agent 配置精确记录的登记，需要为 CALL 目标补充记录，否则这些 CALL 以“agent 不可用”失败。内置图纸（未指定目标、`default` 或 `omni_doll`）以 `omni_doll` 身份运行。

升级注意（系统阶段与导入由系统执行）：chat 的系统阶段、对话导入与 MCP 写入前的确定话题改由系统以 `hivememory:system` 认证的 root 工作 actor 执行。随仓库发布的 `system_principals.yaml` 已包含这条登记；自定义过该文件的部署需要补上（`kind: local-process`、`adapters: [local]`、`allow_system_actor: true`，不声明 `credential_env`），否则 chat 注册、导入与 MCP 写入、更新以 403 `unknown_principal` 拒绝，与调用方自己的 principal 未登记同一原因。`workspace_actors.yaml` 需要为每个用于这些用途的 Workspace 登记该用户的 `system`，默认登记已有；只登记了用户级记录的部署会以 403 `actor_not_admitted` 拒绝。交互记录的发起者仍是参与的 Agent，导入交互标识不变。没有 `memory.search` 的 Agent 不再做预检索。

升级注意（接入登记的 `system` 声明范围与外部入口）：`allow_system_actor` 默认 `false`。自定义过 `system_principals.yaml` 的部署需要为 server 的登记显式设为 `true`，否则管理路由以 403 `system_actor_not_allowed` 拒绝；Profile 注入脚本使用的本地来源同理。导入改为以 Claude Code 自己的 principal 与凭据认证：服务端与插件需要一起更新，并在两侧配置同一份凭据；只更新服务端时，旧连接器的导入以 400 `request.principal_required` 拒绝，连接器保留游标，配置完成后补发，不丢失轮次。导入交互标识由 principal 参与推导，迁移后同一外部轮次得到新的标识，只有“已应用但确认在升级时丢失”的轮次会被再导入一次。

升级注意（principal 的 Agent 限定）：插件页登记的来源带 `allowed_agent_ids`，初始只能声明插件的缺省 Agent。以 `HIVEMEMORY_AGENT_ID` 让 harness 声明其他 Agent 的请求以 403 `agent_not_allowed_for_principal` 拒绝，需要在设置页或登记文件中把那个 Agent 加入该来源可声明的 Agent。没有这个字段的旧登记不限定，需要限定时自己补上。

升级注意（外部 harness 改由插件页接入）：两份模板删除了四个 harness 的来源与访问记录，新生成的登记不接入任何外部 harness，要在插件页安装插件之后才能连接。已经生成的生效登记不变，其中的四个 harness 登记被插件页识别为已安装，原有的 `credential_env` 与环境变量凭据照常使用。管理接口不再提供外部来源的登记、轮换与删除。

升级注意（访问登记改为模板加本地文件）：`configs/system_principals.yaml` 与 `configs/workspace_actors.yaml` 移出版本控制，仓库改为发布同目录的 `*.example.yaml` 模板。在原 checkout 中升级时两个文件留在原处，成为本机的生效登记，内容不变。其他 checkout 拉取这次改动时，git 会删除这两个文件；本地改过时拉取被拒，先把它们复制到别处再拉取，拉取后放回原处即可，没有改过的，下次启动从模板重新生成。以后模板新增的登记不会进入已有的生效登记，升级说明会写明需要补上的内容。

登记的字段语义、用户级记录规则、随仓库发布的模板与认证授权模型见 [认证与访问登记](../workspace/authentication.md#2-两类访问登记)第 2 节。

### 1.2 Alice 会话预算与压缩

`ModelDefinition.context_window` 是可选的正整数，单位为总窗口 token；模型登记在 `configs/models.yaml`（本机的生效文件，从模板 `models.example.yaml` 生成，第 3 节），模型管理 API 支持读写，显式 null 清除登记。它不作为生成参数透传给提供商。Alice 按实际解析模型与请求覆盖后的 `max_tokens` 计算输入上限：总窗口减去生成上限和安全余量，未登记窗口时使用下表默认值。

输入预算由 `AgentRuntimeConfig`（`alice.runtime`）解释，独立于历史压缩：

| 字段 | 默认值 | 作用 |
|:---|---:|:---|
| `default_context_window` | `65536` | 未登记模型的保守总窗口，必须大于 0 |
| `safety_margin` | `2048` | 估算误差预留 token，允许 0 |

这两个字段只从 `alice.runtime` 读取，不提供 `alice.compaction` 位置的别名。`alice.compaction` 的配置模型是 `CompactionConfig`，只控制视图压缩，默认值如下：

| 字段 | 默认值 | 作用 |
|:---|---:|:---|
| `enabled` | `true` | 自动减重与摘要开关；关闭时忽略已有检查点，历史超出输入上限时以 `compaction_failed` 结束，输入守卫仍有效 |
| `trigger_ratio` | `0.75` | 完整视图超过输入上限的此比例时压缩 |
| `target_ratio` | `0.5` | 压缩后目标占输入上限的比例 |
| `recent_raw_ratio` | `0.25` | 最近完整轮次原文预算占输入上限的比例，允许 0 |
| `tool_result_excerpt_chars` | `2000` | RUN 摘录与其他保留型工具结果正文限长 |
| `summary_max_tokens` | `1024` | 摘要正文估算 token 上限；生成另受模型输出上限约束 |
| `summary_input_tool_chars` | `2000` | 摘要输入中每条工具消息字符上限 |
| `summary_timeout_seconds` | `60` | 每次摘要调用超时秒数 |
| `max_references` | `16` | 引用条数上限，允许 0 |
| `reference_max_chars` | `256` | 单条引用字符上限，超长引用忽略，不截成错误地址 |

比例上限均为 1，触发与目标比例必须大于 0；其余长度与超时必须大于 0。默认比例按固定样本做过预算校准，不代表对真实模型质量的保证。算法、回退与已知限制见 [Agent Runtime](../alice/agent-runtime.md#31-会话上下文视图)。摘要复用本轮模型，没有独立的辅助模型配置；经设置页保存时 `enabled` 与 `trigger_ratio` 立即生效（第 2.1 节），其余参数重启运行实例后生效，不影响会话容量上限或原文保存规则。

## 2. 来源与优先级

当前 `BaseSettings` 的来源顺序为：

```text
显式构造参数
  > HIVEMEMORY__* 环境变量
  > .env / configs/.env
  > provider 动态凭证扫描
  > 个人覆盖文件 config.local.yaml（与主配置文件同目录）
  > configs/config.yaml（或 HIVEMEMORY_CONFIG_PATH 指定文件）
  > file secrets
```

各来源按层级合并：上层只替换自己写出的叶子，同一段中没有写出的字段仍取下层的值。

**数据根**：环境变量 `HIVEMEMORY_DATA_ROOT` 指定数据根（`config/files.py` 的 `personal_configs_dir()`）。设置后，本机的个人配置都在 `<数据根>/configs`：`config.local.yaml`、`models.yaml`、`providers.secrets.yaml`、两份访问登记与 `principals.secrets.yaml`、`management.token`；随程序发布的 `config.yaml` 与各 `*.example.yaml` 模板仍从源码位置推导的 `configs` 读取（`SHIPPED_CONFIGS_DIR`）。`.env` 与配置中相对路径的数据目录（模型缓存、记录系统的数据库、旧版本的冷归档、Artifact、保存的生成工作）按工作目录解析，桌面客户端以数据根为工作目录启动后端。不设置时，个人配置与模板同在仓库的 `configs`，与开发方式相同（[桌面客户端](../frontend/desktop-client.md#5-数据根)）。

嵌套环境变量使用 `HIVEMEMORY__` 前缀和 `__` 分隔，例如：

```text
HIVEMEMORY__SCHEDULER__TICK_SECONDS=1
HIVEMEMORY__GATEWAY__WORKFLOW__DEFAULT_REQUEST_TIMEOUT_MS=8000
HIVEMEMORY__PROVIDERS__DEEPSEEK__API_KEY=...
```

环境变量的旧名字已经移除：`HIVEMEMORY__QDRANT__` 下的十项（对应 `patchouli.storage`），以及 `HIVEMEMORY__LLM__GATEWAY__` / `HIVEMEMORY__LLM__LIBRARIAN__` 下的 `TEMPERATURE`、`MAX_TOKENS`（对应 `gateway.llm` 与 `patchouli.llm`）。它们不在配置树中，按根配置对环境变量的宽松规则会被静默忽略，设置随之丢失；所以进程环境或 `.env` 中出现时以 `ValueError` 加载失败，错误逐个列出对应的正式名字，例如 `HIVEMEMORY__QDRANT__PORT` 改为 `HIVEMEMORY__PATCHOULI__STORAGE__PORT`。直接指定模型、密钥或地址的更早的旧变量同样不再接受。

`.env` 只由 HiveMemory 读取，不导出到进程环境。litellm 在缺省模式下导入时，会把它从自己的安装目录往上找到的 `.env` 写进进程环境：开发时 venv 在 checkout 里，找到的就是 checkout 的 `.env`，以别处为工作目录的进程（如以数据根为工作目录的试验实例）因此会读到不属于它的配置。HiveMemory 在导入 litellm 之前，若没有设置 `LITELLM_MODE`，把它设为 `PRODUCTION`，关掉这一步。

提供商凭证 `HIVEMEMORY__PROVIDERS__<NAME>__API_KEY` / `__API_BASE` 不属于主配置：动态 provider 名不能由静态 alias 枚举，由 `provider_credentials_from_env()` 单独扫描（进程环境变量优先，其次是 `.env`），结果直接交给 `ProviderRegistry` 作为只读的环境层，不进入 `HiveMemoryConfig`。

默认配置文件不存在时使用默认值和环境变量；显式指定的 `HIVEMEMORY_CONFIG_PATH` 不存在会抛 `FileNotFoundError`。YAML 解析失败当前记录 error 并返回空配置源，最终由 Pydantic 默认值和其他来源继续构造。解析成功后，配置文件的顶层键必须是 `HiveMemoryConfig` 已声明的配置段：出现写错或已删除的段（例如 `passive_ingress`）时以 `ValueError` 加载失败，并指出段名与文件路径，而不是被根配置的宽松规则静默丢弃。配置文件受版本控制，不保存密钥：任何非空的 `api_key` 同样让加载失败，错误指出字段路径与密钥应在的位置，不包含密钥本身。主配置中的 `api_key` 只能来自环境变量与 `.env`。

### 2.1 个人覆盖与保存

仓库中的 `config.yaml` 受版本控制，是随版本更新的默认值；本机的个人改动写进同目录、不受版本控制的 `config.local.yaml`（已加入 `.gitignore` 与 `.dockerignore`），主配置文件由 `HIVEMEMORY_CONFIG_PATH` 指定时，覆盖文件在那个文件旁边。覆盖文件不存在表示没有个人改动；存在时与 `config.yaml` 一样拒绝未知的顶层段与写入的密钥。默认值指不含覆盖文件的合成结果：代码默认值、`config.yaml`、`.env` 与环境变量（`load_default_config()`）。

主配置接口（`server/routers/config.py`）区分两份配置：

- **运行配置**是启动时装配的配置对象树（`HiveMemorySystem.config`），组件持有其中的配置段。启动之后不再整体替换，只有立即生效的字段被原地改写。
- **期望配置**是下次启动将装载的配置，即包含覆盖文件在内的全部来源的合成结果。

三个接口：

- `GET /api/v1/config` 返回 `config`（完整的期望配置，覆盖全部配置段，密钥打码）、`immediate_fields`（保存后立即生效的字段路径）与 `pending_restart`（期望值与运行值不同、等待重启的字段路径，以点分隔；切换了类型的策略整段算一个路径）。
- `POST /api/v1/config` 接收完整配置，校验通过后把与默认值不同的叶子写进覆盖文件（原子替换），与默认值相同的叶子不写，改回默认值的字段因此从覆盖文件中消失，没有任何不同时删除覆盖文件；`config.yaml` 不被写。可切换类型的策略（带 `type` 的子结构）切换类型时整段写出，类型不变时只写变化的叶子但带上 `type`，下层配置缺少这一段时也能确定结构。写入之后从文件重新装载期望配置，其中立即生效、且与运行值不同的字段原地写入运行配置，响应与 `GET` 相同。覆盖文件写入失败时不改写运行配置。各步之间没有 `await`，两次保存不会交错。
- `GET /api/v1/config/defaults` 返回默认值；把它原样保存即清空覆盖文件。

立即生效的字段由 `system/running_config.py` 的 `IMMEDIATE_FIELDS` 列出，每一项的使用方都持有运行配置中的同一个对象，并在每次用到时读取：

| 区域 | 字段 |
|:---|:---|
| 编译 | `memory_compiler.retrieval_context.strategy.max_memory_tokens`；`attachment_compiler.max_total_context_chars` |
| Alice | `alice.compaction.enabled`、`trigger_ratio`；`alice.runtime.max_loop_iterations`、`default_context_window` |
| 附件与会话 | `attachment_parser.max_raw_bytes`；`workspace.sessions.max_sessions_per_workspace`、`max_turns_per_session` |

其余字段在启动时被抄进派生对象或用来建立资源（连接、模型、调度任务、组件 LLM 参数等），保存后列在 `pending_restart` 中，重启后生效；`server_principal_id`、日志与默认语言同样如此。原地改写发生在事件循环中，单个字段的读写是原子的；正在进行的一次检索可能前一个字段读到旧值、后一个读到新值，影响只在一次请求之内。

环境变量与 `.env` 的优先级高于覆盖文件：被它们设置的字段，在页面上保存的值不生效，期望配置仍是环境变量的值。

## 3. Registry 解析

`SystemAssembler` 在装配时：

1. 以环境变量中的提供商凭证（`provider_credentials_from_env()`）创建 `ProviderRegistry`，它另外装载 `providers.secrets.yaml`；
2. 创建引用该 registry 的 `ModelRegistry`；
3. 把 Gateway 的 `gateway.llm` 经 `ModelRegistry.resolve` 解析为 LLM 请求参数：模型取 `model_id` 对应的模型定义（`"default"` 或不给为注册表的默认模型），凭证取该模型 provider 的 Provider 凭证，选择中给出的 temperature、top_p 与 max_tokens 覆盖模型默认值，未给出的取模型默认值；思考强度 reasoning_effort 没有模型默认值，选择中给出时原样交给提供商，不给就不发送；配置为 `null` 时没有请求参数，Gateway 按无 LLM 运行；
4. 把请求参数与唯一的 LLM 服务一同注入 Gateway。

[组合根](./composition.md#13-llm-bundle)把注册表的 `resolve` 交给 Patchouli。只有开启进展写作时才在装配阶段解析一次 `patchouli.llm`，此时未指定模型配置或找不到选中的模型都会让装配失败。

组件配置的类型是 `ModelSelection`（`core.models.model_definition`），与 Alice 会话请求的选择同一类型：`model_id` 与四个生成参数都可以不给，模型与凭证不能在配置文件或环境变量中直接指定。随仓库发布的配置为两个组件写了生成参数，因为它们是组件任务的要求：Gateway 的话题路由与查询分析需要稳定的短 JSON 输出（temperature 0、max_tokens 512）；Patchouli 的 temperature 0.3 与 max_tokens 32768 是拆除之前的馆长一次结算输出多条记忆时定下的，输出被截断时任务失败，现在写一条进展只输出一段正文，用不到这个上限；放进模型定义会让它们随模型记录被其他使用方连带修改。Gateway 另外关闭了思考（reasoning_effort `none`）：DeepSeek 的模型默认开启思考，推理计入输出上限并拖长响应，话题路由常常超出几秒的步骤时限、改走续接上一轮的兜底，输出还可能在 JSON 写完之前被截断；思考模式下 temperature 也不生效。这个值原样交给提供商，换成不接受它的模型时要删掉，否则每次调用都会在 SDK 或提供商处被拒绝。Patchouli 没有写这一项，沿用提供商的默认。

模型注册表的生效文件 `configs/models.yaml` 是本机的个人配置，不受版本控制（已加入 `.gitignore` 与 `.dockerignore`）；仓库只发布同目录的模板 `models.example.yaml`。默认路径的生效文件不存在时，`ModelRegistry` 从模板原样复制一份（保留注释），之后模型页面的读写只针对生效文件，模板保持原样；显式传入的路径不存在时以空注册表运行，不从模板生成。复制与原子写入和访问登记共用 `config/files.py`。

这一步把凭证解析从业务请求热路径移开。解析只在装配时进行一次：模型页面与 Provider 页面的修改，Gateway 在重启后生效。请求参数不写回配置对象，是因为主配置接口读写的就是这个对象：写回会让提供商密钥经 `/api/v1/config` 读出、在保存时进入个人覆盖文件；Gateway 的模型、凭证与采样参数只来自它自己的配置段，共享的 LLM 服务不持有任何一方的配置（[System 组合根](./composition.md#13-llm-bundle)）。Alice 的模型参数不经组件配置，由 Agent Profile、会话覆盖经同一个 `ModelRegistry.resolve` 逐帧解析。注册表提供模型和 provider 元数据，但不拥有某次请求的执行状态。

## 4. 配置所有权与兼容边界

- Gateway timeout 由 `gateway.workflow.default_request_timeout_ms` 控制；Chat 应用只能传入更小的 request timeout，不能扩大系统默认 deadline；
- Import Bus 的 Gateway 请求时限与最近轮数由 `gateway.workflow.default_request_timeout_ms` 与 `gateway.context_preparation.session_turn_limit` 单一持有，`import_bus` 不重复定义同一事实；
- RuntimeEvent 的 buffer/queue 配置只影响观测容量，不改变业务状态；
- 项目版本属于构建事实，不是运行配置；`system.version` 已从配置模型和示例 YAML 中移除，版本唯一来源是 `src/hivememory/_version.py`；
- 配置模型只声明已有消费者的运行时控制；
- 各配置段拒绝未知键（`extra="forbid"`）：写错或已删除的键让配置校验失败，启动与 `POST /config` 都显式报错，不会被静默丢弃后让人误以为生效；根配置 `HiveMemoryConfig` 例外，模型本身忽略未知的顶层键，因为它同时接收环境变量与 `.env`，其中有不属于配置树的变量（如 `HIVEMEMORY_CONFIG_PATH`）；配置文件只承载配置树，未知的顶层段在装载配置文件时另行拒绝（第 2 节）；
- `i18n.language` 是 HiveMemory 唯一的语言设置，只接受 `zh` 与 `en`，由组合根在装配运行配置时设置一次，并先于在构造时读取语言的组件；提示词、MCP 文字、HTTP 错误说明与插件 skill 都跟随它（[全局 i18n](./i18n.md)）。构造配置对象本身没有全局副作用，`GET /config/defaults` 与 `POST /config` 的校验都不改变运行中的语言，保存的新语言重启后生效；
- `logging` 段由 server 生命周期在加载配置后、装配系统之前应用，模块入口与直接运行 uvicorn 的行为一致。`level` 只接受 `DEBUG`、`INFO`、`WARNING`、`ERROR`、`CRITICAL`，决定根 logger 的级别与控制台、文件输出的下限；`format` 作用于这两项输出，默认格式带上 `trace_id` 与 `span_name`：任务进程中的日志与该进程的运行时事件共用 `trace_id`，进程之外是 `system/main`；`console_output` 控制 stderr 输出；`file_path` 非空时追加写入该文件（相对路径按工作目录解析，缺失的目录会创建），并按本地日期切分：`file_path` 始终是当天的日志，跨过零点后的第一条记录把此前的内容改名为 `<file_path>.YYYY-MM-DD`，归档全部保留、不自动清理；两项都关闭时不输出。`event_file_path` 非空时，运行时事件另写入该文件，每行一个事件的 JSON，目录创建与按日切分同 `file_path`；它不受 `level` 影响，事件不进入日志输出，为空时不记录（[可观测性](../components/observability.md#51-事件记录文件)）。开启 WebSocket 广播且 `websocket_level` 更低时，根 logger 放宽到广播级别，控制台与文件仍只输出 `level` 及以上。入口只替换自己装上的输出，不移除测试框架或 WebSocket 广播的 handler。uvicorn 的服务日志（启动、关闭与 ASGI 异常）与 `warnings` 的警告并入根 logger，与应用日志同一格式、同一去处，只有 uvicorn 在应用启动前打印的几行仍走它自己的 stderr；请求由请求日志中间件在 debug 级别逐条记录，uvicorn 的访问日志关闭；LiteLLM 自身逐次调用的 INFO 日志不输出，调用由 `LiteLLMService` 在 debug 级别记录；MCP SDK 的 logger 只输出警告及以上，它对每个无状态请求都记录一行会话结束。WebSocket 广播按 `websocket_namespaces` 的 logger 前缀与 `websocket_level` 放行，配置文件放行全部 `hivememory.*` 模块：日志只记生命周期、配置、少数状态变化与失败的原因（[日志与运行时事件](../governance/observability/logs-and-events.md)第 2 节），全部模块的失败都能在运行页的日志标签中看到。`POST /config` 保存的日志配置在下次启动时生效。
- 密钥不属于受版本控制的配置文件：Provider 凭证由 `ProviderRegistry` 管理（`.env` 与 `providers.secrets.yaml`），主配置中只有 Qdrant 的 `api_key`，运行时从环境变量与 `.env` 取得，主配置接口响应打码、保存时既不修改也不写入密钥（[配置指南](../help/configuration.md#5-主配置与生效边界)）。模型定义没有 `api_key` 与 `api_base`：`ModelRegistry` 解析的密钥与地址只来自模型 `provider` 对应的 Provider 凭证，同一提供商的连接凭证因此只有一处，单个模型需要不同的密钥或地址时另登记一个 provider 名称；`models.yaml` 中写入非空 `api_key` 或 `api_base` 的模型在加载时被跳过并记录错误，与其他无效的模型定义一样不进入注册表。忽略这些残留值会让请求改用 provider 的密钥或地址，而不是写入者以为的那一个，因此不静默丢弃。

升级注意（组件模型配置移到各自子系统）：`shared.llm` 已删除，`shared.llm.gateway` 移到 `gateway.llm`、`shared.llm.librarian` 移到 `patchouli.llm`；`config.yaml` 中留有 `shared.llm` 时加载失败，错误指出两段的新位置。两段的类型是 `ModelSelection`，只有 `model_id`、`temperature`、`top_p`、`max_tokens` 与 `reasoning_effort`，写为 `null` 表示组件不使用 LLM：写了 `model`、`api_base`、`provider` 或 `context_window` 的，因未知键加载失败，先在 `models.yaml` 登记模型、在 Provider 页面或 `.env` 保存凭证，再改为 `model_id`。`gateway.topic_router` 与 `gateway.user_query_analysis` 的 `model_override` 已删除，残留时同样加载失败，需要不同的分析模型时改 `gateway.llm.model_id`。环境变量 `HIVEMEMORY__LLM__GATEWAY__MODEL` / `__API_KEY` / `__API_BASE` / `__PROVIDER` 及 `LIBRARIAN` 下的同名变量不再生效，嵌套形式的 `HIVEMEMORY__SHARED__LLM__...` 让加载失败。`POST /api/v1/chat` 的会话覆盖字段由 `generation_options` 改为 `model_selection`，其中的 `model` 改为 `model_id`；前端随之更新，浏览器中保存的会话覆盖在加载时迁移。

升级注意（密钥移出主配置）：`shared.providers` 已从主配置删除，`config.yaml` 中留有这一段时，`shared` 段因未知键加载失败；把其中的 `api_base`（与可能写入的 `api_key`）移到 `.env` 的 `HIVEMEMORY__PROVIDERS__<NAME>__API_BASE` / `__API_KEY`，或在 Provider 页面保存，再删除这一段。曾经由主配置页面保存过的 `config.yaml`，Gateway 与 Librarian 段可能写入了解析后的 `model`、`api_key` 并丢掉了 `model_id`：加载会因 `api_key` 失败，删除这些字段并恢复 `model_id`。

升级注意（主配置的个人覆盖）：`POST /api/v1/config` 不再写 `config.yaml`，改写同目录的 `config.local.yaml`。曾经在设置页保存过或手工改过 `config.yaml` 的部署，升级前把与仓库版本不同的部分移到 `config.local.yaml`（只写不同的字段，层级与 `config.yaml` 相同），再把 `config.yaml` 恢复为仓库版本。

升级注意（模型注册表改为模板加本地文件）：`configs/models.yaml` 移出版本控制，仓库改为发布 `configs/models.example.yaml`。在原 checkout 中升级时文件留在原处，成为本机的生效文件。其他 checkout 拉取这次改动时 git 会删除它；在模型页面登记过模型的，先把它复制到别处再拉取，拉取后放回原处，没有改过的，下次启动从模板重新生成。

升级注意（删除的字段）：以下字段没有使用方或名不副实，已删除；配置文件、覆盖文件或 `HIVEMEMORY__*` 环境变量中仍有它们时启动失败，错误指出键名：

- `system.name`、`system.debug`（随仓库发布的 `.env.example` 曾写有 `HIVEMEMORY__SYSTEM__DEBUG`，从 `.env` 中删除这一行）与 `gateway.commands.enabled`：没有使用方；
- `shared.embedding.default.model_name`：存储层的嵌入模型固定为 BGE-M3（`Xenova/bge-m3`），配置的模型不是 BGE-M3 时此前也被换回；
- `patchouli.storage.vector_dimension` 与旧环境变量 `QDRANT__VECTOR_DIMENSION`：建集合时取嵌入模型给出的维度（BGE-M3 为 1024）；
- `scheduler.enabled` 已删除，调度器照常运行，周期检查用 `scheduler.tasks.enable_perception_scan` 控制。
- `alice.koakuma.enabled`：与 `alice.koakuma.mtp_prompt.enabled` 重复控制 MTP 教学，教学只由后者控制；
- `gateway.user_query_analysis.default_top_k` 与 `patchouli.retrieval.default_top_k` 已删除，当前没有对外的记忆检索配置。

升级注意（模型级凭证覆盖删除）：模型页面与 `/api/v1/models` 不再接受或返回模型级的 `api_key` 与 `api_base`（请求中的这两个字段被忽略，响应不再有 `api_key_masked` 与 `api_base`）。曾经在模型页面填写过覆盖值的 `models.yaml`，对应模型在启动时被跳过：把密钥与地址移到这个模型的 Provider（或为它另登记一个 Provider 名称），再删除这两个字段后重启。跳过的模型不在注册表中，修复之前经模型页面保存任何模型，都会让它从文件中消失；两项都为 `null` 的旧文件照常加载，下次保存时这两个字段被移除。

配置扩展必须先判断它属于哪一个所有者；不能为了方便在 `HiveMemoryConfig` 添加一个字段，然后让多个子系统各自解释不同含义。

## 5. 当前限制

- 部分历史环境变量仍保留兼容映射，清理前不能假设只有嵌套新格式；
- registry 只在进程装配时形成解析结果，运行中 provider/model 配置变更不会自动热重载；
- 主配置只有第 2.1 节列出的字段在保存后立即生效，其余字段需要重启；没有重启后端的入口，也没有进程内的重新装配。

## 6. 配置变更检查

1. 新字段是否有唯一所有者和唯一真相源？
2. 是否改变了来源优先级？删除或改名的环境变量，出现时是否明确拒绝并指出新名字？
3. 凭证是否仍只通过环境变量/secret 进入，而不会写入配置文件或覆盖文件？
4. 该字段是装配期事实还是请求期控制？是否被错误地在两处同时读取？要加入立即生效的字段，先确认每个使用方都持有运行配置中的同一个对象并在用到时读取，没有抄写或缓存。
5. 配置失败是应该阻止装配，还是允许明确的保守默认？是否有测试证明？

## 7. 验证入口

- `tests/unit/system/test_config_agent_runtime.py`（来源合并、覆盖文件与差异）
- `tests/unit/system/test_running_config.py`（立即生效的字段与等待重启）
- `tests/unit/server/routers/test_config.py`（主配置接口）
- `tests/unit/system/test_model_registry.py`
- `tests/unit/system/test_provider_registry.py`
- `src/hivememory/config/`（`app.py` 为根配置与加载）
- `tests/unit/architecture/test_package_layers.py`（`config.app` 的使用约束）
