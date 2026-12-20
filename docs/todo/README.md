---
title: Todo
status: current
owner: project
scope: small-defects-and-technical-debt-rules-and-index
last_reviewed: 2026-12-19
---

# Todo

本目录用于范围较小、排期灵活的缺陷和技术债，写法见文末的“规则”。

当前事项：

- [Memory 域之外的时间语义统一](./time-semantics-outside-memory-domain.md)：限流器、耗时统计与话题域的时间字段仍用墙钟或 naive 时间；
- [自定义背景，以及桌面端界面偏好的持久化](./custom-background-and-preference-persistence.md)：自定义背景与毛玻璃，以及重启后保留主题等界面偏好；
- [前端细节优化：动效、响应速度与自适应布局](./frontend-ui-polish.md)：前端 UI 优化之后剩下的细节；
- [保存后修改 Agent 别名，并实时更新所有引用](./agent-alias-rename.md)：改名时访问登记、接入声明等引用随之更新；
- [引用记忆面板的“相关度”](./referenced-memory-relevance.md)：相关度条需要后端交出检索分数；
- [WorkspaceAsset Store 中没有生产调用方的方法](./workspace-asset-store-unused-methods.md)：只在测试中调用的方法，逐个补上使用方或删除；
- [多条提取后被动提取的记忆膨胀与低留存](./passive-extraction-volume-and-retention.md)：被动提取新建过多、留存偏低的证据与度量；
- [查询分析的提示词命中前缀缓存](./query-understanding-prefix-cache.md)：每轮都变的材料排在固定规则之前，固定规则命不中前缀缓存，用量也没有观测；
- [主动写入与更新的提示词命中前缀缓存](./active-generation-prompt-prefix-cache.md)：草稿与修改指令排在稳定的背景之前，背景与固定说明命不中前缀缓存；
- [Agent Profile 以 ModelSelection 表达模型选择](./agent-profile-model-selection.md)：Profile 的模型参数改用 ModelSelection；
- [推理模型重新加载时的事件循环停顿](./model-reload-event-loop-stall.md)：模型重新加载期间其他请求被阻塞数秒；
- [生成查重的决策信号](./generation-dedup-decision-signal.md)：dense top-1 余弦分不开同一工作与同项目的其他记忆；
- [重排模型 int8 与 ONNX 内存池](./reranker-int8-and-onnx-memory.md)：重排模型 int8 的质量与内存评估；
- [丢弃话题前告知它已经生成的记忆](./topic-discard-shows-generated-memories.md)：丢弃确认写明话题已经生成的记忆，删除后不再生成后续记忆；
- [会话 `/compact` 指令](./conversation-compact-command.md)：由 CPU 会话上下文承担的 compact 指令；
- [中期记忆重新接入时复核通用工作队列的职责](./work-queue-runtime-responsibilities.md) | 对照短期与中期的接纳、顺序和失败恢复要求，判断哪些执行机制值得共享
- [Work Queue Runtime 多 lane 拓扑技术债](./work-queue-runtime-lane-topology.md)：唯一的业务队列（记忆生成）自己一套 Runtime 与 Store 的拓扑；
- [补齐 Alice Runtime 健康探针](./alice-health-probes.md)：健康检查只返回装配状态，不验证模型端点与运行中的 frame；
- [UPDATE 登记的基础版本与“基础已变”的提示](./update-base-version-and-base-changed-hint.md)：登记时的基础版本只作记录却仍是意图模型的必填字段，读取句柄的失败提示与实际条件不符；
- [话题库首次建库失败后留下打不开的目录](./topic-store-atomic-first-build.md)：首条建立记录写完之前失败，这个 Workspace 的话题要等维护者删除目录才能恢复；
- [HiveMemorySystem 启动失败时的收尾](./system-startup-failure-cleanup.md) | 启动中断后，顶层停止流程会跳过已经启动和启动到一半的子系统。
- [日常实例迁移旧话题日志之后删除 Lab 中的旧日志读取](./legacy-topic-log-reader-removal.md)：解码旧话题日志的代码只为迁移保留在 Lab；
- [中期生成重新接入时合并两种进展模型](./progress-entry-model-merge.md)：短期库的 `ProgressEntry` 与 `TopicData` 上的 `TopicProgressEntry` 并存；
- [使魔统一在 _register_services 注册](./patchouli-familiar-registration.md)：话题、感知与短期使魔在构造函数里直接构造，其他使魔在生产中不调用的 `_register_services` 里；

已完成的事项，以及升级为计划、并入计划或删除的事项，登记在 [Archived Todo](../archive/todo/README.md)。

## 规则

Todo 只适用于范围较小、排期灵活的缺陷或技术债；大型功能、跨系统重构、身份架构，或需要完整迁移与验收方案的工作形成 Plan（[Plans](../plans/README.md)）。Todo 只保存问题、证据、影响和完成条件，至少包含影响范围、现象或证据、完成条件和追踪链接；项目 Issue 中已有对应事项时链接 Issue，不维护两份详细状态。完成的 Todo 在收尾时删除（[文档治理规范](../DOCUMENTATION.md)第 10 节）。
