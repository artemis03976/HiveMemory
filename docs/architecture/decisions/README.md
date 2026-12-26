---
title: Architecture Decision Records
status: current
owner: project
scope: architecture-decisions
last_reviewed: 2026-12-26
---

# Architecture Decision Records

ADR 记录已经做出、有长期解释价值的架构选择。设计时按[问题](#决策索引)查阅，结合决定的适用条件判断。当前行为以实现和事实文档为准。

## 编写规则

- 文件名用 `NNNN-kebab-case-title.md`，保留 Context、Decision、Consequences、Alternatives、Status 和相关文档。
- 简述决定保护什么、为何舍弃重要备选、代价和适用边界。容易误用时，可用一小段代码或反例说明什么情况值得重新评估。
- 只写已成立的决定和依据。ADR 不依赖活动计划，追溯实施时只链接归档计划。事实文档独立说明当前机制。
- 有效决定标为 `accepted`。被替代时保留原文，标为 `superseded` 并链接新 ADR。失效且无替代时标为 `deprecated`，注明日期与原因，移出当前依据。

## 决策索引

| 遇到的设计问题 | 有效决定 |
|---|---|
| 谁能改变正式状态，交付数据后怎样避免相互影响？ | [ADR-0001　数据的可变性、写入权与边界交付](./0001-data-model-mutability-and-boundary-projection.md) |
| 怎样识别同一操作，何时需要查重、排队或加锁？ | [ADR-0002　全局唯一身份与按需并发保护](./0002-unique-identities-and-minimal-concurrency.md) |
| 读到记忆内容后，什么条件下可以执行？ | [ADR-0003　Memory-as-a-Tool 与 MTP RUN](./0003-memory-as-a-tool-and-mtp-run-boundary.md) |
| 哪些状态归记忆库，断开连接后双方各自保证什么？ | [ADR-0006　管护权与独立工作](./0006-memory-library-custody-criteria-and-independence-contract.md) |
| 哪些步骤应由领域封装，何时由上层组合已有能力？ | [ADR-0007　基础能力、领域封装与上层组合](./0007-domain-capabilities-and-composition.md) |

以下决定已失效，仅供追溯。

- [ADR-0004：执行路径派生缓存的所有权与键控](./0004-execution-path-derived-caches.md)（2026-09-27 失效）
- [ADR-0005：统一 Actor 认证网关与 Workspace 持有的授权](./0005-unified-actor-authentication-and-workspace-authorization.md)（2026-09-27 失效）

从历史设计提炼决定时，还可考察 Gateway 独立、System / Service / Runtime 分层、Agent Runtime 与 MTP Runtime 解耦、MemoryCompiler 的表达边界、异步总线与全局调度。
