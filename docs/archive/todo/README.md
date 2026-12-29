---
title: Archived Todo
status: current
owner: project
scope: completed-todo-history
last_reviewed: 2026-12-28
---

# Archived Todo

本目录保存 2026-11-18 之前已完成的修复与技术债处置历史，它们保持冻结；当前行为从对应事实文档进入，活动待办见 [Todo](../../todo/README.md)。每条登记一行：归档日期、所在的 PR 与替代它的当前文档；处置过程见各事项自身。

此后完成的 Todo 在收尾时删除，不再存入本目录（[文档治理规范](../../DOCUMENTATION.md)第 10 节），只在这里登记一行：标题、完成日期、PR，以及删除前最后版本所在的 commit；仍约束当前实现的结论已写进当前事实文档，处置过程见该 PR 合并到主线的提交说明。

- Work Queue Runtime 多 lane 拓扑技术债：2026-12-28 完成，PR #310，随“通用任务队列轻量化重构”计划完成，lane 注册、Supervisor 与工作存储一并删除，每类工作各用一个进程内队列，见[运行时机制](../../components/runtime-and-bus.md#3-进程内工作队列)第 3 节；文件删除，删除前最后版本在 commit `2ee40c3e`
- HiveMemorySystem 启动失败时的收尾：2026-12-23 完成，PR #302，随“Patchouli 的独立装配与基础生命周期”计划完成，启动中断时宿主先停下已进入启动的组件再传出原因，见 [System 组合根](../../system/composition.md#2-启动顺序)第 2 节；文件删除，删除前最后版本在 commit `61adb3fd`
- 桌面端启动慢：覆盖安装后的首次启动重新编译全部字节码：2026-12-14 完成，PR #284，安装后按打包时记下的清单恢复随包源码的修改时间，见[桌面客户端](../../frontend/desktop-client.md#8-打包与升级)第 8 节；litellm 相关的部分并入[轻量化](../../ideas/lightweight-footprint.md)第 4.3 节；文件删除，主线上最后版本在 commit `5b2e4619`
- 连接器补发同一会话的多份记录时发生乱序：2026-12-14 完成，PR #283，连接器按会话归组、按开始时间依次补发，登记时记下没有处理的会话结构，见 [Import Bus](../../system/import-bus.md#84-结束判定与游标)第 8.4 节；文件删除，删除前最后版本在 commit `9f6360f2`
- PerceptionFamiliar 按机制拆分：2026-12-11 完成，PR #281，拆为感知（接入与读取、话题扫描）、`TopicLifecycle` 与 `TopicMaintenance`，见[短期记忆](../legacy-architecture/patchouli/short-term-memory.md#101-代码里的名字)第 10.1 节；文件删除，删除前最后版本在 commit `5b2e4619`
- Memory alias 后续事项（alias 占用查询没有 payload index）：2026-12-11 完成，PR #280，随记忆核心 SQLite 记录系统解决：alias 查询改在记录系统中进行，活跃 alias 由部分唯一索引约束，见 [MemoryLibrary](../legacy-architecture/patchouli/memory-library.md#12-中期记录系统与派生索引)；文件删除，删除前最后版本在 commit `0f11314d`
- 馆长沉淀在日常材料上的花费：2026-12-09 完成，PR #277，结果改写为治理基线[馆长沉淀花费与模型用量观测现状（2026-12-09）](../../governance/baselines/librarian-cost-and-model-usage-observation-2026-12-09.md)，文件删除，删除前最后版本在 commit `5eb05807`
- 查询分析的话题背景改用 XML 分块：2026-12-06 完成，PR #272，文件删除，删除前最后版本在 commit `1562baf3`
- 合并中止并留下重复：合并目标正等着被吸收，或两个合并同时写同一条记忆：2026-11-20 并入 v0.8.0 计划“写入时的更新：馆长修订、主动 UPDATE 与合并改用编辑集”，文件删除，删除前最后版本在 commit `9ab2b431`
- [engines 对上层的既有导入](./engines-upward-imports.md)：2026-11-09，PR #207；[系统架构概览](../../architecture/overview.md)、[MemoryLibrary](../legacy-architecture/patchouli/memory-library.md)
- [RUN 目标的可执行性检查](./run-target-executability-check.md)：2026-11-07，PR #189；[能力层](../../workspace/capability.md#7-引用读取的副作用)、[MTP 契约](../../contracts/mtp.md)
- [统一前端 mock fallback 的状态披露](./frontend-mock-fallback-disclosure.md)：2026-11-07，PR #189；[状态与传输](../../frontend/state-and-transports.md#6-mock-降级边界)、[管理页面](../../frontend/management-views.md)
- [WorkspaceAsset 内部归属与操作身份拆分](./workspace-asset-ownership-identity-split.md)：2026-11-06，随 [WorkspaceAsset 的归属拆分](../plans/workspace-asset-ownership-split.md)完成，PR #185；[WorkspaceAsset](../../workspace/assets.md#3-身份与归属)
- [本机 HTTP 管理接口不证明调用方](./local-http-management-access.md)：2026-11-05，PR #182；[认证与访问登记](../../workspace/authentication.md#1-两阶段认证)、[配置指南](../../help/configuration.md#51-访问登记)
- [运行时事件没有持久的记录](./runtime-events-not-persisted.md)：2026-11-03，PR #175；[可观测性](../../components/observability.md#51-事件记录文件)、[System 配置](../../system/configuration.md)
- [维护任务空转也发事件](./maintenance-event-noise.md)：2026-11-03，PR #174；[运行时机制](../../components/runtime-and-bus.md#22-运行结果与事件)、[可观测性](../../components/observability.md)
- [部分失败事件没有稳定原因码](./failure-event-reason-codes.md)：2026-11-03，PR #173；[事件契约](../../contracts/routes-and-events.md#44-失败与降级观测)、[可观测性](../../components/observability.md)
- RuntimeEvent 生产端迁移后续：2026-11-03 转入[日志与运行时事件](../../governance/observability/logs-and-events.md)治理主题的工作包 W6，文件删除，删除前最后版本在 commit `afbd7075`
- [Memory 管理页列表不全与检索](./frontend-memory-library-listing.md)：2026-11-02，PR #171；[前端管理页面](../../frontend/management-views.md#11-当前能力)、[MemoryLibrary](../legacy-architecture/patchouli/memory-library.md)
- [模型级密钥覆盖写入受版本控制的 models.yaml](./model-registry-api-key-override.md)：2026-11-01，PR #166；[System 配置与注册表](../../system/configuration.md#4-配置所有权与兼容边界)、[配置指南](../../help/configuration.md#4-配置-model-registry)
- [MTP READ 截断正式记忆的正文](./mtp-read-content-truncation.md)：2026-11-01，PR #165；[MemoryCompiler](../legacy-architecture/patchouli/memory-compiler.md#4-envelope-targets)、[MTP 契约](../../contracts/mtp.md#32-read)
- [生成组件测试的分类与重复覆盖](./generation-component-test-classification.md)：2026-11-01，PR #164；[Patchouli 生成](../legacy-architecture/patchouli/generation.md#4-查重与合并)
- [主配置保存把密钥写入受版本控制的 YAML](./config-secrets-written-to-yaml.md)：2026-11-01，PR #159；[System 配置与注册表](../../system/configuration.md)、[配置指南](../../help/configuration.md#5-主配置与生效边界)
- [生成材料的筛选与截断](./generation-material-filtering-and-truncation.md)：2026-10-31，PR #150；[Patchouli 生成](../legacy-architecture/patchouli/generation.md)、[感知与短期话题](../legacy-architecture/patchouli/perception.md)
- [Import Bus 真实使用观察](./import-bus-real-use-observation.md)：2026-10-30，PR #148，owner 决定不再逐项跟踪；[生成查重的决策信号](../../todo/generation-dedup-decision-signal.md)
- [任务进程中无生产使用方的代码与可合并小项](./task-process-unused-paths.md)：2026-10-30，PR #145；[任务进程](../../workspace/task-process.md)
- [记忆编辑可以给非 Profile 记忆写入 agent_config](./memory-edit-agent-config-type-check.md)：2026-10-27，PR #140；[Patchouli 生成](../legacy-architecture/patchouli/generation.md)
- [话题折叠计入交互提交的处理时限](./topic-fold-in-interaction-apply.md)：2026-10-27，PR #139；[感知与短期话题](../legacy-architecture/patchouli/perception.md)
- [模型推理移出事件循环](./inference-off-event-loop.md)：2026-10-27，PR #138；[Patchouli](../legacy-architecture/patchouli/overview.md)
- [日志配置段的级别、格式与输出没有生效](./logging-config-not-applied.md)：2026-10-19，PR #135；[System 配置](../../system/configuration.md)
- [构造根配置会改写进程默认语言](./config-construction-resets-default-language.md)：2026-10-19，PR #135；[i18n](../../system/i18n.md)
- [v0.7.0 代码收敛清单](./v0.7.0-code-convergence.md)：2026-10-19，PR #134；[AGENTS.md](../../../AGENTS.md)
- [Profile 管理列表的可见性语义](./agent-profile-management-list-visibility.md)：2026-10-16，PR #123；[System 应用服务](../../system/application-services.md)
- [测试套件冗余收敛后续](./test-suite-redundancy-follow-ups.md)：2026-10-16，PR #123；[测试设计规范](../../governance/testing/test-design-standards.md)
- [kernel 遗留命名清理](./kernel-legacy-naming.md)：2026-10-12，PR #118；[MTP Runtime](../../alice/mtp-runtime.md)、[Chat 视图](../../frontend/chat-view.md)
- [检索分数阈值与候选截取收敛](./retrieval-hybrid-threshold-with-reranker.md)：2026-10-12，PR #117；[Patchouli 检索](../legacy-architecture/patchouli/retrieval.md)
- [TaskProcess 容器的职责与依赖方向](./task-process-container-ownership.md)：2026-10-04，PR #106；[任务进程](../../workspace/task-process.md)
- [WorkspaceAsset 上传的认证上下文与 scope 不一致](./workspace-asset-upload-access-scope-mismatch.md)：2026-10-04，PR #106；[能力层](../../workspace/capability.md#1-三个调用面)
- [Memory Alias 重名缺陷](./memory-alias-uniqueness.md)：2026-09-27，PR #103；[MemoryLibrary](../legacy-architecture/patchouli/memory-library.md)、alias 后续 Todo（已完成删除，删除前最后版本在 commit `0f11314d`）
- [AgentProfile 模型演进](./agent-profile-model-evolution.md)：2026-09-27，PR #103；[Alice](../../alice/README.md)、[第五代架构 Idea](../../ideas/fifth-generation-architecture.md)
- [MTP 缓存命中作用域重验](./mtp-cache-scope-revalidation.md)：2026-09-14，PR #99，继续作为隔离回归基线；[MTP 契约](../../contracts/mtp.md)
- [记忆来源与作者语义](./memory-provenance-vs-authorship.md)：2026-09-06，PR #96；[Artifacts](../legacy-architecture/patchouli/artifacts.md#25-来源与归属语义)
- [Topic 关闭时的失败隔离](./topic-shutdown-per-topic-failure-isolation.md)：2026-09-05，PR #95；[感知与短期话题](../legacy-architecture/patchouli/perception.md)
- [ShortTermMemoryStore 边界收敛](./short-term-memory-store-boundary-cleanup.md)：2026-09-02，PR #95；[MemoryLibrary](../legacy-architecture/patchouli/memory-library.md)

## 升级为计划、并入计划或删除的事项

这些事项没有归档文件，历史由版本控制保留：

- “用户消息为空的一轮不开新话题”：2026-12-06 升级为[话题路由：新话题只由明确的请求开启](../../plans/topic-opened-by-explicit-request.md)，删除前的最后版本见 commit `445289b5`；
- “导入轮次被落进另一个外部会话的话题”：2026-12-04 删除。话题按内容跨会话归并是有意的设计（[短期记忆](../legacy-architecture/patchouli/short-term-memory.md#3-基本概念)），owner 决定不再作为问题考虑。删除前的最后版本见 commit `f8fd7112`；
- “Memory 可见性策略前端组件”：2026-11-11 并入[管理页修改记忆可见性](../plans/memory-visibility-management.md)计划（已归档），TEAM 不开放，删除前的最后版本见 commit `3cfdec9d`；
- “建立前端身份状态所有权”：2026-11-09 删除。后端拒绝的呈现已修复，见[状态与传输](../../frontend/state-and-transports.md#31-http-错误解析)；身份切换时的持久化、失效与清理不再单独追踪，owner 决定出现登录或 Workspace 切换时再计划。删除前的最后版本见 commit `3cfdec9d`；
- “Memory Garden 接入真实语义检索”：2026-11-02 并入 [Memory 管理页列表不全与检索](./frontend-memory-library-listing.md)（已归档），删除前的最后版本见 commit `46c82c8c`；
- “Gateway 与 Librarian 的旧式直配路径”：2026-11-01 升级为[模型选择统一为 ModelSelection，组件模型只经注册表解析](../plans/llm-config-retirement.md)（已归档），删除前的最后版本见 commit `190accd2`；
- “导入的 MCP 读取在轨迹中显示 alias”：2026-10-30 并入[工具解析链路重写计划](../plans/v0.7.1-tool-call-parsing-chain.md)，删除前的最后版本见 commit `051625d9`；
- “总线路由的类型化与静态签名检查”：2026-10-12 升级为[总线路由类型化与 mypy 门禁](../plans/v0.7.0-typed-bus-routes.md)，删除前的最后版本见 commit `8faa0b7`；
- “A1 访问边界返工”：2026-10-02 升级为[同名计划](../plans/v0.7.0-a1-access-boundary-rework.md)；
- “Page Folding 跨入口上下文与证据后续技术债”：2026-10-01 按前台与后台拆分后删除，删除前的最后版本见 commit `74b5056`；后台缺口并入 [Page Folding Raw Evidence Idea](../../ideas/PatchouliPageFoldingRawEvidenceDesign.md)，前台缺口并入 [Turn 内上下文折叠 Idea](../../ideas/long-running-agent-intra-turn-context-folding.md)，通用压缩集中到[短期记忆与上下文压缩](../../ideas/short-term-memory-and-context-compaction.md)。
