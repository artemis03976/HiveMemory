# HiveMemory Coding Agent 规范

## 1. 工作原则

- 默认用中文沟通和提交。提交与 PR 标题用 `类型:中文描述`，冒号后不空格。类型取 `feat`、`fix`、`docs`、`refactor`、`test`、`chore`。主线 squash 合并时沿用 PR 标题。代码、日志和错误信息沿用现有语言。
- 只做本次任务需要的改动，保留用户已有修改。不要顺手重命名、格式化、迁移或清理无关文件。
- 当前行为以成熟代码、测试、配置和已完成基线为证。核对公共契约，不猜测路由、事件、错误、版本或配置。规划、调研和历史记录都不能证明功能已经落地。

### 1.1 控制复杂度

- 采用能满足目标的最简完整方案。新增类型、端口、DTO、状态、层或配置项要有实际生产使用方，测试不算。除非 owner 明确要求，不为假设中的扩展预留抽象。见 [ADR-0002](docs/architecture/decisions/0002-unique-identities-and-minimal-concurrency.md)。
- **不要从假设的异常反推业务需求。** 先保证核心流程正确，守住既定契约和不变量，首版无须防住所有可能的故障。权衡发生概率、实际损害、恢复难度和防护成本。后果可以接受时，说明边界即可，不把额外的恢复保证写成验收条件或固化进测试。
- 同一事实只保留一个权威来源。生产中不会出现的输入不写分支，尚不支持的边界用结构化错误明确拒绝，避免用兜底、重试或兼容分支掩盖问题。
- 简化时说明原有行为改由什么保证。范围内能保留行为、局部回退的改动由 Agent 决定。范围外的冗余和风险在交付时指出或登记为 Todo。

### 1.2 可读性与代码风格

以 owner 不借助 Agent 也能读懂和修改为准。先读相邻代码，沿用领域术语、类型标注、错误处理与日志风格。同一概念不另起名字，不同概念不共用名字。

函数只做一件事，优先顺序执行与提前返回。避免深层嵌套、用异常控制常规分支和只转发一次的包装。正确性依赖的前提尽量用结构保证，做不到时在代码旁简述理由。

### 1.3 设计协作

- 按 owner 当次要求工作。只讨论时不改文件，只提取草稿时按[草稿规则](docs/plans/README.md#从问题到草稿)写到 `draft`。探索时用真实场景比较取舍。
- 要求补全时，核对既有决定和实现，默认一轮给出可整体审阅的方案。按 [Plans 成型条件](docs/plans/README.md#成型时补齐的内容)判断何时结束设计。能在既定边界内局部验证、回退的细节交给实施者，无需逐项请示。
- owner 决定方向、交付范围、难以撤回的取舍，以及第 3、4 节所有权、不变量或对外承诺的变化。先完成不依赖答复的部分，集中说明真正的分歧、依据、推荐方案及影响。区分已定约束与建议，未答复不视为同意。
- 存在阻塞时按 Plans 规则登记，保留 `draft`。条件满足就同步状态、索引与路线图，无需另开一轮讨论。成型不自动开始实施。收到反馈只修订受影响的部分。

### 1.4 分阶段实施与验收

遵守 [Plans 的阶段验收规则](docs/plans/README.md#分阶段实施与验收)。先核对起始提交、上次验收范围和工作树，说明本阶段的交付与验证。一次只实施一个阶段，结果不能依赖后续改动。设计前提失效或必须改变冻结内容时，停下说明证据、影响与建议，等 owner 决定。

**每阶段独立验证、自审、提交并报告，停下等 owner 明确验收。** 反馈在本阶段修正，重新验证并提交。仅在 owner 明确授权连续实施指定阶段时，才可按同样要求逐阶段推进，到约定节点停下。

## 2. 开始任务前

1. 运行 `git status --short`，辨认并保护已有改动。
2. 按任务查阅 [README](README.md)、[项目概览](docs/PROJECT.md) 和相关架构、契约或专项规范。改动第 3、4 节涉及的区域前，先读对应的当前设计文档。
3. 用 `rg`、`rg --files` 查实际入口、状态所有者、调用方和已有测试，明确改动范围与要验证的行为。

## 3. 当前架构与所有权

包只能依赖同层或更低层。详见[系统架构概览](docs/architecture/overview.md)与[包分层测试](tests/unit/architecture/test_package_layers.py)。

| 层 | 包 | 约束 |
| --- | --- | --- |
| L0 | `core`、`config`、`utils`、`i18n`、`_version` | 公共模型、协议、事件常量与配置段。Core 不做业务编排、I/O 或可变状态管理 |
| L1 | `components` | 总线、调度、队列等进程内机制，不持有业务状态或做业务判断 |
| L2 | `engines`、`infrastructure`、`prompts`、`memory_library` | 算法、适配与存储。`memory_library` 只供 Patchouli 和 engines 使用，目前只有 Agent Profile 与话题两个库 |
| L3 | `workspace`、`patchouli`、`gateway`、`alice` 与 `agent_runtime` | 子系统间只导入对方公开的 `contracts`。`alice` 与 `agent_runtime` 同属一个子系统 |
| L4 | `system` | 组合根、门面与系统级服务。只有入口层可导入 |
| L5 | `server`、`mcp_server` | HTTP 和 MCP 适配器，经门面取得服务，不重写业务流程 |

下层需要上层能力时声明端口，由组合根注入。任务进程经 CPU 端口执行任务，执行者经操作入口提交请求。其他跨子系统业务调用走 [GlobalSystemBus 公开路由](docs/contracts/routes-and-events.md)。提供方在 `contracts` 声明类型化路由，调用方直接导入，`core` 只提供路由原语和公共模型等基础契约。不得持有对方的 Runtime、Service、Controller、存储客户端或 local bus。

需要结果、失败传播或完成确认时使用 RPC。Pub/Sub 只做发布方不依赖结果的通知。`RuntimeEvent` 仅供观测。缓存、队列、注册表、调度器与事件总线默认进程级共享，`workspace_id` 观测标签不能用于授权或分区。

### 状态与职责

- **System** 的 `HiveMemorySystem` 负责装配、门面、生命周期、模型注册和接入认证。System 持有 Import Bus 控制状态，负责就绪检查和共享设施启停，业务授权交给 Workspace。
- **Workspace** 负责准入、逐次授权、会话、附件工作集和任务进程。`workspace.process` 持有进程表，编排 chat、CPU 分配与交互提交。写入意图、读取视图、完整引用解析与记录、原子缓存和 Profile 读取都归 Workspace。
- **Gateway** 负责拦截、解析命令与分析话题和查询，产出 `GatewayDecision`。不执行命令、检索、生成或交互提交。
- **Patchouli** 拥有 Memory、Topic、Interaction、Artifact、Profile 与记忆任务，负责话题确认与建立、交互应用、感知、生成、检索和存储。它正在这条分支上从零重建：目前有 Agent Profile 的管理与解析，以及按调用方指定的话题接收一轮交互。两项业务默认关闭，各由业务配置段的 `enabled` 在 `PatchouliRuntime` 装配时决定，都关闭时仍是一座可启停的空书库。chat 与 Import Bus 还没有接到接收交互上。独立运行与接入宿主都经 `PatchouliSystem`。没有真实的提供方就不挂载公开路由，也不为调用方伪造回答。本文涉及 Patchouli 的其余流程只说明契约约定的行为，相应能力重建前无法走通。当前实现见 [Patchouli 的当前实现](docs/patchouli/README.md#当前实现)，`docs/patchouli/` 中标明描述当前实现的小节之外停在拆除之前，不能当作当前实现。
- **Alice** 负责本次 Agent run 的 frame、turn events、MTP、工具、CALL 和 ACK 别名清单。执行者经 Workspace 提交操作，Alice 不直接请求 Patchouli 或写入正式记忆。

### 访问与身份

- [能力层](docs/workspace/capability.md)的 root API 与 actor API 互不导入。HTTP 管理只用 root API。系统操作、任务进程的系统阶段与取消由保留的 `system` 经 `authorize_root` 授权。`workspace.process` 在能力层中只导入 root API。
- 操作入口是 actor API 唯一调用方，门面不暴露 actor API。`authorize_agent` 只在 actor API 入口调用，按工作 actor 的访问登记白名单逐次授权 READ、SEARCH、RUN、WRITE、UPDATE、CALL。Profile 不赋权。不要添加授权方法或将管理操作开放给 actor。
- 按[身份与授权](docs/workspace/identity-and-authorization.md)的约束，工作 actor 只在认证侧构造，限于进程记录、线程记录与入口调用链，不交给资源 owner。`IdentityScope` 只在授权点组装，限于一次操作。两者不进入 CPU、持久化记录、事件或后台任务。标签与操作快照不参与授权。资源 owner 在公共边界把 scope 拆为归属与发起者，先核对 Workspace，再按资源策略检查可见性。
- 只经 `ProcessThreads` 派生、结束、解析[执行线程](docs/workspace/execution-threads.md)和取得派发话题。线程表按句柄对象身份核对，线程未结束且进程运行中才存活。CPU 只持不透明句柄，经 `OperationSubmitter` 提交请求。请求只携带操作参数，不能指定身份、线程、`process_id` 或切换 Workspace。
- [会话](docs/workspace/sessions.md)归 Workspace，管理只经 root API。同一会话同时只允许一个任务进程。原文不删改，压缩只产生检查点。

## 4. 关键流程不变量

- [任务进程](docs/workspace/task-process.md)经 Gateway 决策后在 PREPARE 读取 Profile、派生主线程、预检索、确认已有话题并分配 CPU。预检索由主线程经操作入口提交，请求关闭了检索或检索计划为跳过时不检索。检索命中由 actor API 随每次检索记录，不依赖本轮结局。
- 主动对话的新话题在首次写入时建立，未写入则在交互应用时建立。已建话题不补偿删除。Actor 有输出时封口，进入 FINALIZE 后经 root API 提交并等待应用，再写会话，话题取交互实际所在的话题。没有应用成功时仍写会话，话题为空，进程以失败结束。准备失败、进程异常或无输出时不提交。
- 用户停止时保留部分输出并提交，接受停止即结束全部线程，CPU 取消收尾不能依赖 actor 操作。FINALIZE 前交付方离开或系统关闭会丢弃本轮，进入后拒绝停止，断连不撤回提交。关闭进程时释放附件租借，系统关闭时最后清理附件工作集。
- [Import Bus](docs/system/import-bus.md)认证来源、参与者与系统，按外部会话串行处理。与 chat 共用 `seal_interaction` 和唯一的 root API `submit_interaction`。参与 Agent 作为数据传入。提交前按交互标识查进度，已应用或仍在应用的不再路由和提交。写入时已确定话题的轮次沿用该话题，未确定才以 `PASSIVE_MEMORY` 取话题路由。等待应用后按结局确认，不返回记忆上下文。不运行 Alice、MTP、命令、检索或回复生成。
- [MCP](docs/contracts/mcp.md) 经操作入口 `execute_request` 提交，只开放检索、读取、写入和更新，不建任务进程。写入与更新必须提供确定话题的回调，检索与读取不得带回调。actor API 授权后才调用回调，由 Import Bus 经唯一的 root API `determine_topic` 为本轮确定话题。两个 root 方法各自在入口授权一次。
- [WRITE/UPDATE 的 ACK](docs/workspace/read-view-and-write-intents.md)只保证 Workspace 已登记意图且 Patchouli 生成队列已接纳。派发后不因失败、取消、停止或断连撤回。正式持久化由 Patchouli 结算。[MTP](docs/contracts/mtp.md) 只允许根 frame 发起 CALL，子 frame 以被调用方身份运行，禁止递归。
- Gateway 局部失败只在仍满足终态不变量时保守降级。不得静默吞掉投影、终态校验、装配错误和取消。

改动上述边界、公共路由或事件、访问、取消与关闭、预检索、话题确定或交互提交顺序时，同步审查 `docs/contracts/`、`docs/architecture/`、相关测试与文档晋升条件。

## 5. Python 后端规范

- Python 版本、依赖、格式和静态检查以 [pyproject.toml](pyproject.toml) 为准。保持类型标注，复用现有模型、路由常量和结构化错误。公共模型、配置键或契约变化时，同步调整消费者和测试。
- 正确传播 `asyncio.CancelledError`。外部调用使用已有超时，关闭时释放自建任务与资源。时间敏感逻辑用可控时钟或相对时间。错误保留类型、阶段与诊断信息，不用宽泛捕获把异常改成成功或空结果。
- `config.app` 只供 `system` 与 `server` 使用。组件只接收自己的配置段，不持有根配置或自行加载，缺配置显式失败。业务参数与模型清单分别在 `configs/config.yaml`、`configs/models.yaml`。密钥、地址、端口与运行开关用环境变量。
- 遵守[日志与运行时事件](docs/governance/observability/logs-and-events.md)第 2 节，关联标识用 `key=value`，不记录内容。不得提交真实密钥、`.env`、Qdrant 数据或日志。版本只取 `src/hivememory/_version.py`，涉及版本时运行 `python scripts/check_version_consistency.py`。
- 代码目录不放 README。注释、docstring 和字段 `description` 直接说明行为、不变量和理由，不引用文档路径、章节、计划、批次或决定编号。测试和前端同样适用，见[文档治理规范](docs/DOCUMENTATION.md)第 11 节。

## 6. 测试与验证

改动或评审测试前按任务查阅[测试设计规范](docs/governance/testing/test-design-standards.md)。先找可能的生产缺陷和已有覆盖，在做出判断的最低可测层扩展权威测试。验证可观察结果，保持被测边界真实，不用固定 `sleep` 等待异步结果。契约有意变更时同步改写或删除旧测试，不为已删除的符号写墓碑测试。

先做定向验证，再按影响范围运行跨边界测试、静态检查与必要的全量门槛。命令与运行条件查 [pyproject.toml](pyproject.toml) 和 [CI](.github/workflows/ci.yml)。真实基础设施或 LLM 测试只在确有需要且具备服务、凭据与费用授权时运行。

## 7. 文档与设计变更

- 改动或评审前按任务查阅[文档治理规范](docs/DOCUMENTATION.md)及对应类型的目录 README。一个机制只在一处完整说明。事实文档面向新读者，从问题和例子讲清机制，保留关键取舍与失败语义。
- 规划先看 [ROADMAP 近期工作](docs/ROADMAP.md#近期工作)，顺序只在那里维护。可储备多份草稿，一次集中设计一个问题，至多实施一份计划。每份计划对应一个独立验收的 PR，不依赖其他计划仍在变化的设计。
- [Idea](docs/ideas/README.md) 与 [Plan](docs/plans/README.md) 写当前设计，候选明确标出，不记讨论过程。提取计划保留 Idea 中仍有价值的假设和取舍，不回写排期或进度。
- 未收尾的设计留在 Idea、Plan 或 Todo。满足[文档晋升门禁](docs/DOCUMENTATION.md#27-开发分支设计稿晋升门禁)后，按最终实现和测试更新受影响的事实文档，处理计划、索引和引用。核对状态、owner、`last_reviewed`、链接和代码入口。

## 8. 完成任务前的自检

审阅最终 `git diff`，运行 `git diff --check`，确认范围、架构边界和验证结果。交付时简述改动及理由、增删的概念、实际运行的命令与结果、未运行的检查及原因、剩余风险和未处理的简化点。
