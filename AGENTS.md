# HiveMemory Coding Agent 规范

## 1. 工作原则

以 owner 当次要求和[当前阶段目标](docs/ROADMAP.md#近期工作)为准。功能开发看实际使用有何改善，研究看假设能否验证，架构建设看基础能力能否独立工作、怎样组合。架构阶段可以交付经实现验证的内部能力，无须顺带补齐上层业务。

### 1.1 架构与复杂度

**严禁为任何工程完整度或防御，在任何阶段私自添加未经设计允许的任何代码**

- **从数据和职责出发。** 同一事实只保留一个权威来源，由状态所有者保证相应的不变量。上层先组合已有能力。确有缺口时，按数据本身的语义扩展底层，避免给每个调用方各写一个相似方法。
- **沿整条调用链判断。** 看实际组合复用了什么，换掉或移除一项能力会牵动谁。已经取得的结果尽量直接使用。重复读取、计算或校验时，辨明它保护的独立约束。
- **给未定的设计留空间。** 生产代码中的新抽象要有实际用途，测试和设想中的调用方不算。有调用方仍要判断职责放在哪一层。前提失效时重看原设计，避免叠加兼容层。
- **按实际风险取舍。** 守住既定契约。不要从假设的异常反推业务需求。风险可接受时说明边界即可，无须承诺额外恢复能力。见[幂等、重试与并发保护](docs/governance/reliability/idempotency-and-retry.md)。

### 1.2 可读性与代码风格

以 owner 能独立理解和修改为准。沿用相邻代码的术语、类型和错误处理。优先顺序执行与提前返回，避免纯转发的包装。简化时说明原有保证由谁承担。

### 1.3 设计协作

只讨论时不改文件。获准编写计划后，在同一份[草稿](docs/plans/README.md#从问题到草稿)中细化设计。讨论和落笔都要分清已定约束与候选方案，关键设计用简短代码串起提供方与使用方。

方向、交付范围、难以撤回的取舍及第 3、4 节所有权、不变量或对外承诺的变化由 owner 决定。确需裁决的[阻塞问题](docs/plans/README.md#阻塞问题)集中列出选项与影响，不预选答案，未答复不视为同意。已有答复直接采用，衍生设计由 Agent 作为候选方案推演。

### 1.4 分阶段实施与验收

计划成型不自动开始实施。在已定边界和验收承诺内，Agent 可根据证据替换候选设计，自行决定可验证、可回退的实现细节。若需改变已定内容，登记阻塞问题并说明依据，受影响部分等 owner 决定。

按 [Plans 的阶段验收规则](docs/plans/README.md#分阶段实施与验收)，**每阶段独立验证、自审、提交并报告，停下等 owner 明确验收。** 仅在 owner 明确授权连续实施指定阶段时推进到约定节点。

## 2. 开始任务前

运行 `git status --short`，保留已有改动，只处理本次范围。按需从 [README](README.md) 和[项目概览](docs/PROJECT.md) 查阅相关文档。项目架构取舍查[有效 ADR](docs/architecture/decisions/README.md#决策索引)，组件组合、数据交付等问题查[工程规范](docs/governance/README.md#工程规范)。改动第 3、4 节涉及的区域前核对相应设计与契约。沿实际入口查调用方、状态所有者和测试，当前行为以代码、配置和验证结果为准。

默认用中文沟通和提交。提交与 PR 标题用 `类型:中文描述`，类型取 `feat`、`fix`、`docs`、`refactor`、`test`、`chore`，主线 squash 沿用 PR 标题。代码、日志和错误信息沿用现有语言。

## 3. 当前架构与所有权

包只能依赖同层或更低层。详见[系统架构概览](docs/architecture/overview.md)与[包分层测试](tests/unit/architecture/test_package_layers.py)。

| 层 | 包 | 约束 |
| --- | --- | --- |
| L0 | `core`、`config`、`utils`、`i18n`、`_version` | 公共模型、协议、事件常量与配置段。Core 不做业务编排、I/O 或可变状态管理 |
| L1 | `components` | 总线、调度、队列等进程内机制，不持有业务状态或做业务判断 |
| L2 | `engines`、`infrastructure`、`prompts`、`memory_library` | 算法、适配与存储。`memory_library` 只供 Patchouli 和 engines 使用。各库的职责见[书库](docs/patchouli/memory-library.md) |
| L3 | `workspace`、`patchouli`、`gateway`、`alice` 与 `agent_runtime` | 子系统间只导入对方公开的 `contracts`。`alice` 与 `agent_runtime` 同属一个子系统 |
| L4 | `system` | 组合根、门面与系统级服务。只有入口层可导入 |
| L5 | `server`、`mcp_server` | HTTP 和 MCP 适配器，经门面取得服务，不重写业务流程 |

下层需要上层能力时声明端口，由组合根注入。任务进程经 CPU 端口执行任务，执行者经操作入口提交请求。其他跨子系统业务调用走 [GlobalSystemBus 公开路由](docs/contracts/routes-and-events.md)。提供方在 `contracts` 声明类型化路由，调用方直接导入，`core` 只提供路由原语和公共模型等基础契约。不得持有对方的 Runtime、Service、Controller、存储客户端或 local bus。

需要结果、失败传播或完成确认时使用 RPC。Pub/Sub 只做发布方不依赖结果的通知。`RuntimeEvent` 仅供观测。缓存、队列、注册表、调度器与事件总线默认进程级共享，`workspace_id` 观测标签不能用于授权或分区。

### 状态与职责

- **System** 的 `HiveMemorySystem` 负责装配、门面、生命周期、模型注册和接入认证。System 持有 Import Bus 控制状态，负责就绪检查和共享设施启停，业务授权交给 Workspace。
- **Workspace** 负责准入、逐次授权、会话、附件工作集和任务进程。`workspace.process` 持有进程表，编排 chat、CPU 分配与交互提交。写入意图、读取视图、完整引用解析与记录、原子缓存和 Profile 读取都归 Workspace。
- **Gateway** 负责拦截、解析命令与分析话题和查询，产出 `GatewayDecision`。不执行命令、检索、生成或交互提交。
- **Patchouli** 管护 Memory、Topic、Interaction、Artifact、Profile 与记忆任务。独立运行与宿主共用 `PatchouliSystem`，按需装配。没有提供方就不挂载路由，也不伪造结果。重建分支的可用能力见[当前实现](docs/patchouli/README.md#当前实现)。下文涉及尚未接通的流程时，只说明应保留的契约。
- **Alice** 负责本次 Agent run 的 frame、turn events、MTP、工具、CALL 和 ACK 别名清单。执行者经 Workspace 提交操作，Alice 不直接请求 Patchouli 或写入正式记忆。

### 访问与身份

- [能力层](docs/workspace/capability.md)的 root API 与 actor API 互不导入。HTTP 管理只用 root API。系统操作、任务进程的系统阶段与取消由保留的 `system` 经 `authorize_root` 授权。`workspace.process` 在能力层中只导入 root API。
- 操作入口是 actor API 唯一调用方，门面不暴露 actor API。`authorize_agent` 只在 actor API 入口调用，按工作 actor 的访问登记白名单逐次授权 READ、SEARCH、RUN、WRITE、UPDATE、CALL。Profile 不赋权。不要添加授权方法或将管理操作开放给 actor。
- 按[身份与授权](docs/workspace/identity-and-authorization.md)的约束，工作 actor 只在认证侧构造，限于进程记录、线程记录与入口调用链，不交给资源 owner。`IdentityScope` 只在授权点组装，限于一次操作。两者不进入 CPU、持久化记录、事件或后台任务。标签与操作快照不参与授权。资源 owner 在公共边界把 scope 拆为归属与发起者，先核对 Workspace，再按资源策略检查可见性。
- 只经 `ProcessThreads` 派生、结束、解析[执行线程](docs/workspace/execution-threads.md)和取得派发话题。线程表按句柄对象身份核对，线程未结束且进程运行中才存活。CPU 只持不透明句柄，经 `OperationSubmitter` 提交请求。请求只携带操作参数，不能指定身份、线程、`process_id` 或切换 Workspace。
- [会话](docs/workspace/sessions.md)归 Workspace，管理只经 root API。同一会话同时只允许一个任务进程。原文不删改，压缩只产生检查点。

## 4. 关键流程不变量

- [任务进程](docs/workspace/task-process.md)的预检索受请求和检索计划控制，由主线程经操作入口提交。actor API 随每次检索记录命中，不依赖本轮结局。
- 有输出时封口，经 root API 提交并等待应用结果，再写会话。成功时取实际话题，失败时话题留空，进程失败。已建话题不补偿删除。准备失败、进程异常或无输出时不提交。
- 用户停止保留部分输出，结束全部线程，取消收尾不依赖 actor 操作。FINALIZE 前断连或关机会丢弃本轮，进入后拒绝停止，断连不撤回提交。关闭时先释放附件租借，最后清理工作集。
- [Import Bus](docs/system/import-bus.md) 认证来源、参与者与系统，按外部会话串行。与 chat 共用封口和 root 提交入口，沿用已确认归属，按应用结果确认，不运行 Agent 或返回记忆上下文。
- [MCP](docs/contracts/mcp.md) 只经 `execute_request` 提交检索、读取、写入、更新，不建进程。写入与更新在 actor 授权后通过回调确定话题，检索与读取不带回调。
- [WRITE/UPDATE 的 ACK](docs/workspace/read-view-and-write-intents.md)只保证意图已登记、生成队列已接纳。派发后不因失败、取消、停止或断连撤回。正式持久化由 Patchouli 结算。[MTP](docs/contracts/mtp.md) 只允许根 frame 发起 CALL，子 frame 以被调用方身份运行，禁止递归。
- Gateway 只在满足终态不变量时降级，不能吞掉投影、终态校验、装配错误和取消。

改动边界、公共契约或关键流程时，同步核对相关架构、契约、测试与文档晋升条件。

## 5. Python 后端规范

- 版本、依赖与静态检查见 [pyproject.toml](pyproject.toml)。公共模型、配置或契约变更时同步消费者和测试。
- 传播 `asyncio.CancelledError`，沿用外部调用超时，关闭时释放自建任务与资源。保留结构化错误，不能把失败伪装成成功或空结果。
- `config.app` 只供 `system` 与 `server` 使用。组件只接收自己的配置段，缺配置显式失败。业务参数和模型清单见 `configs/config.yaml`、`configs/models.yaml`。密钥、地址、端口与运行开关用环境变量。
- 按[日志规范](docs/governance/observability/logs-and-events.md)用 `key=value` 记录关联标识，不记录内容。不得提交密钥、`.env`、Qdrant 数据或日志。版本只取 `src/hivememory/_version.py`，涉及版本时运行 `python scripts/check_version_consistency.py`。
- 代码目录不放 README。注释与字段说明写行为和理由，不引用文档路径、计划或决定编号。测试和前端同样适用。

## 6. 测试与验证

按[测试设计规范](docs/governance/testing/test-design-standards.md)在做出判断的最低可测层验证行为。先定向验证，再按影响范围扩展，命令与条件见 [CI](.github/workflows/ci.yml)。真实基础设施或 LLM 测试须具备服务、凭据与费用授权。

## 7. 文档与设计变更

遵守[文档治理规范](docs/DOCUMENTATION.md)和对应目录 README。近期顺序只在 [ROADMAP](docs/ROADMAP.md#近期工作) 维护。一次集中设计一个问题，至多实施一份计划。[Idea](docs/ideas/README.md) 指导方向，有实质变化时集中整理。具体设计留在 [Plan](docs/plans/README.md)，通过[晋升门禁](docs/DOCUMENTATION.md#27-开发分支设计稿晋升门禁)后再按最终实现更新事实文档。

## 8. 完成任务前的自检

审阅 `git diff`，运行 `git diff --check`。简述改动理由、验证结果、未验证的部分及剩余风险。确认范围、架构边界和验证结果。交付时简述改动及理由、增删的概念、实际运行的命令与结果、未运行的检查及原因、剩余风险和未处理的简化点。
