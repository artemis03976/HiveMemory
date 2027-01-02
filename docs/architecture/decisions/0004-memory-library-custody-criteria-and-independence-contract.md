---
title: ADR-0004 记忆库的管护权与书库的独立运行
status: accepted
owner: project
scope: memory-library-custody-criteria-and-independence-contract
decided_at: 2026-09-23
last_reviewed: 2027-01-01
---

# ADR-0004：记忆库的管护权与书库的独立运行

## Context

书库把各个库的开闭集中到了一处，存储仍可能依赖业务。原型分支 `dev/memory-redesign` 的 `18154947` 中，话题库需要在同一线程开闭和读写。`PatchouliSystem` 先启动话题运行时，再把它的线程交给 `MemoryLibrary.open`。没有装配话题库时，书库本身并不要求这条线程。问题出在想保留话题存储、撤掉话题业务时。

另一处边界出现在读取侧。[已失效的 ADR-0002](./0002-execution-path-derived-caches.md) 曾根据当时的消费路径把读取缓存交给 Alice。今天执行者可以更换，读取视图仍要同时服务原生与外部调用。

## Rationale

**存储需要在业务变化后仍能工作。** 即使 Patchouli 能脱离宿主启动，若读回原文还得先运行负责判断话题归属的业务，就无法单独使用已经写成的资料。介质要求同一线程，是存储需要满足的条件。把这个条件交给某种业务维持，就让那种业务决定了资料何时可读。三级记忆也有同样的区别。用短期材料生成中期记忆需要两层协作，查阅已写成的中期记忆却无须启动短期加工。

**管护一份状态，要看谁能独立说明它何时成立、何时失效。** 写入意图在正式记忆形成之前就可供执行者读回。即使生成工作已接纳，意图的登记和正式内容的写成仍是两件事。缓存副本也有自己的淘汰时机，权限会在原文未变时撤回。将这些状态留在库外，书库只需对接收的资料和维持读写所需的运行条件负责。

## Decision

### 管护权随实际交接确定

Patchouli 管护已接收的材料、正式记忆及其版本与来源。Workspace 管理执行者的会话、挂载资产、写入意图登记和读取视图。判断一份状态归哪一侧，先看它是谁的工作产物，再看另一侧已经接收了什么。

- 交互封口并成功提交后，库内管护接收的原文。前台会话仍由 Workspace 维护。
- 派发写入意图后，执行者仍能从 Workspace 读回意图。物化出的正式记忆归 Patchouli 管护，消费意图不转移登记表的管理权。

管护权回答哪个组件对正式状态负责。资源属于哪个 Workspace、哪位 Agent 有权使用它，是另外两个问题。

### 书库独立开闭馆

Patchouli 的书库（`MemoryLibrary`）统一管理已装配的存储资源。连接、目录占用、索引和存储介质要求的执行条件由存储侧负责取得与释放。上层选择使用哪些库，书库开闭馆不依赖话题、感知、生成、检索或宿主先运行。

**空书库是合法装配。短期、中期和长期记忆允许各层单独运行。** 只装配一层时，这一层能够管理自己的存储、读写自己的资料。需要其他层材料的具体操作可以有依赖，不能把这项依赖变成整座书库开馆或该层独立读写的前提。

### 库内状态与缓存

库内禁止持有持久化资产的缓存副本、执行者的工作状态以及访问授权结论的缓存。库内运行时状态不算缓存，例如打开的连接、目录锁和在途工作的进度。判断时看用途。把已经读出的记忆正文留给下次读取，即使放在运行时对象里，仍是资产缓存。

## Alternatives

**让业务运行时统筹存储操作。** 单一消费者可以复用已有线程，统一安排顺序。代价是每个独立使用该库的场合都得带上这项业务，或另行复刻它的执行条件。下面比较两种装配方式，反例为示意。

```python
# 反例  读回话题原文之前必须先提供话题运行时
async def open_library(library, topic_runtime):
    await topic_runtime.run(library.open)

# 正例  只装配话题存储，不启动话题业务
async def read_topic(config, workspace, topic_id):
    library = MemoryLibrary(config)
    topics = library.add_topics()
    try:
        await library.open()
        return topics.get_topic(workspace, topic_id)
    finally:
        await library.close()
```

**把读取缓存放在正式资产旁。** 写入方可以就地清除旧副本，但书库不可达时，执行者连已经取得的副本也用不了。若在 Workspace 再放一份供读取视图使用，一次修订就要处理两处副本的失效。把副本留在读取侧，代价是它要自行判断副本是否仍可交付。

## Consequences

空书库能开闭馆，各库的读写可以分别验证。反过来，断开 Patchouli 后，宿主仍能履行自己的职责，依赖缺失的操作明确报告不可用。库内写入的成功不依赖库外缓存的失效确认，通知无人接收或接收失败也不撤销已经成立的写入。

存储侧为此要自行管理介质资源，跨层加工仍需在实际组合处验证。三级记忆分层独立运行是设计要求。各库已能单独验证的能力见[书库](../../patchouli/memory-library.md#开馆与闭馆)。

## Status

Accepted（2026-09-23）。2026-09-27 从边界宪章拆出。2026-12-26 修订，明确书库的存储职责、分层独立性和缓存边界。

## Related documents

- [书库的当前实现](../../patchouli/memory-library.md)与[开闭馆入口](../../../src/hivememory/memory_library/library.py)
- [Patchouli 当前可用能力](../../patchouli/README.md#当前实现)与[书库装配测试](../../../tests/unit/memory_library/test_library.py)
- [Workspace 读取视图与写入意图](../../workspace/read-view-and-write-intents.md)
