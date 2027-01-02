---
title: Architecture Decision Records
status: current
owner: project
scope: architecture-decisions
last_reviewed: 2027-01-01
---

# Architecture Decision Records

ADR 解释 HiveMemory 在几种可行的设计中选择了哪一种，为什么舍弃其他方案。设计时按[问题](#决策索引)查阅。当前实现查[架构与子系统文档](../README.md)，可复用的工程原则查[工程规范](../../governance/README.md)。

## 编写规则

从 HiveMemory 特有的取舍写起。例如，执行者与记忆库各自管护哪些状态，适合写成 ADR。如何让缓存副本与原值隔离，归入工程规范。

文件名用 `NNNN-kebab-case-title.md`。按下列问题组织正文，简单的决定可以合并论述。

- **Context**　什么目标或实际矛盾促成了这个问题？交代与选择有关的思想来源、旧设计和局限。
- **Rationale**　哪些要求需要同时成立？解释它们如何影响选择，哪些前提变了就值得重审。
- **Decision**　明确已经作出的选择及适用范围，给尚未决定的实现留出空间。
- **Alternatives / Consequences**　其他可行方案能解决什么，按同样的目标衡量又会失去什么？说明所选方案的收益和代价。用代码正反例检验差异，例子不能代替理由。
- **Status / Related documents**　保留决定日期、状态和可核对的依据。ADR 不依赖活动计划，追溯计划只链接归档材料。

**分清历史和推演。** 写“曾采用”或“当时因此放弃”时，给出能支持这项陈述的记录。代码可以证明当时怎样运行，设计稿可以说明当时考虑过什么。缺少原始动机记录时，直接说明今天的判断。除非注明历史出处，Alternatives 中的方案按当前目标比较，不代表项目曾经实施或否决过它们。

复核时设想替换现有实现。读者能否据此判断新方案要保住什么，又可以改变什么？

有效决定标为 `accepted`。被替代时保留原文，标为 `superseded` 并链接新 ADR。失效且无替代时标为 `deprecated`，注明日期与原因，移出当前依据。

## 决策索引

### 资源与使用者

| 遇到的设计问题 | 有效决定 |
|---|---|
| 何时沿用记忆身份，何时建立新资产？话题为什么可以先于首轮交互存在？ | [ADR-0005　资源身份与生命周期](./0005-resource-identity-and-lifecycle.md) |
| 谁写下、谁能读、谁管护，会改变记忆所属的 Workspace 吗？ | [ADR-0006　资源归属与 Workspace](./0006-resource-ownership-and-workspace.md) |
| 委派任务或提交交互时，谁在操作，谁是记录中的参与者？ | [ADR-0007　Agent 与工作身份](./0007-agent-and-actor-identity.md) |
| 获准进入后能做什么？命中缓存还要检查什么？ | [ADR-0008　使用者对资源的访问与授权](./0008-resource-access-and-authorization.md) |

### 执行与能力

| 遇到的设计问题 | 有效决定 |
|---|---|
| MTP 和 MCP 如何共用一项资源操作？谁负责正式内容？ | [ADR-0009　Workspace 与执行者的资源操作](./0009-workspace-capabilities-and-resource-operations.md) |
| 换掉 Alice 后，谁负责停止、会话写回与任务结局？ | [ADR-0010　任务进程与可替换的执行单元](./0010-task-process-and-replaceable-executors.md) |
| 外部环境能否只用记忆？交回整轮时为什么不能重放操作？ | [ADR-0011　原生运行与外部接入](./0011-native-and-external-integration.md) |

### 记忆架构

| 遇到的设计问题 | 有效决定 |
|---|---|
| 哪些状态归记忆库管护？书库为什么可以空馆或分层运行？ | [ADR-0004　记忆库的管护权与书库的独立运行](./0004-memory-library-custody-criteria-and-independence-contract.md) |
| 换了模型、提示词或窗口预算，哪些资料仍然可用？ | [ADR-0012　记忆资产与消费视图](./0012-memory-assets-and-consumption-views.md) |
| 恢复会话和追溯一件事为什么会读到不同的历史？ | [ADR-0013　会话、交互与话题](./0013-sessions-interactions-and-topics.md) |
| 能读到代码，也有 RUN 许可，为什么仍不能执行记忆？ | [ADR-0001　Memory-as-a-Tool 与 MTP RUN](./0001-memory-as-a-tool-and-mtp-run-boundary.md) |

核对已接通的能力时，查 [Patchouli 当前实现](../../patchouli/README.md#当前实现)和 [MTP 的 RUN 处理](../../../src/hivememory/agent_runtime/mtp/verbs/run.py)。书库的分层独立性是设计要求，空书库、图纸库、话题库、进展库和中期库的实际依赖见[书库](../../patchouli/memory-library.md#开馆与闭馆)。

## 已失效的设计

两篇均于 2026-09-27 失效。保留当时的前提和取舍，供复盘使用。

- [ADR-0002　执行路径派生缓存的所有权与键控](./0002-execution-path-derived-caches.md)曾按当时的消费路径将缓存归给 Alice。执行者改变后，这个判据无法说明谁维护共享的读取状态。现状见 [Workspace 读取视图](../../workspace/read-view-and-write-intents.md)。
- [ADR-0003　统一 Actor 认证网关与 Workspace 持有的授权](./0003-unified-actor-authentication-and-workspace-authorization.md)曾依靠签发对象和有效期表达准入。今天要分别理解工作 actor 的寿命和每次操作的授权。现状见[身份与授权](../../workspace/identity-and-authorization.md)。

## 旧编号对照

2026-12-26 按原先后顺序重新编号。旧版 0003、0004、0005、0006 依次对应现版 0001、0002、0003、0004，原决定日期和状态保留。旧版另三篇的工程原则按下表查找。

| 旧编号 | 当前工程规范 |
|---|---|
| 0001 | [数据的可变性、写入权与边界交付](../../governance/data-model/mutability.md) |
| 0002 | [标识与引用](../../governance/data-model/identifiers.md)、[幂等、重试与并发保护](../../governance/reliability/idempotency-and-retry.md) |
| 0007 | [组件设计与能力组合](../../governance/design/component-design.md) |
