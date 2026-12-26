---
title: ADR-0004 记忆库的管护权与书库的独立运行
status: accepted
owner: project
scope: memory-library-custody-criteria-and-independence-contract
decided_at: 2026-09-23
last_reviewed: 2026-12-26
---

# ADR-0004：记忆库的管护权与书库的独立运行

## Context

早期原型里，书库开馆要借话题运行时的线程。撤掉话题业务，其他库也打不开。另一个容易混淆的例子是写入意图。Agent 需要立刻读回自己刚提交的内容，Patchouli 也要用它生成记忆。谁消费一份数据，无法单独决定谁管护它。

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

## Consequences

可以拿掉上层业务，单独验证空书库的开闭和已装配库的读写。反过来，断开 Patchouli 后，宿主仍能履行自己的职责，依赖缺失的操作明确报告不可用。库内写入的成功不依赖库外缓存的失效确认，通知无人接收或接收失败也不撤销已经成立的写入。

这要求存储侧自行满足介质的运行条件。验证一层可以独立工作，只能证明这一层的能力。跨层加工仍需在实际组合处验证。

## Alternatives

**借用业务线程开馆。** 这会让一种业务决定其他库的存活。下面用话题库举例，反例中的线程调用为示意。

```python
# 反例  关闭话题业务后，连空书库也无法开馆
async def open_library(library, topic_runtime):
    await topic_runtime.run(library.open)

# 正例  只装配话题存储，不启动话题业务
async def read_topic(config, workspace, topic_id):
    library = MemoryLibrary(config)
    topics = library.add_topics()
    try:
        await library.open()
        return topics.get(workspace, topic_id)
    finally:
        await library.close()
```

**按当前消费者、寻址键或失效来源分配管护权。** 换掉执行者会改变消费者，核对 Workspace 要用资源域坐标，更新记忆会使读取副本失效。这三件事都没有把执行者的读取视图交给书库管理。

## Status

Accepted（2026-09-23）。2026-09-27 从边界宪章拆出。2026-12-26 修订，明确书库的存储职责、分层独立性和缓存边界。

## Related documents

- [书库的当前实现](../../patchouli/memory-library.md)与[开闭馆入口](../../../src/hivememory/memory_library/library.py)
- [Patchouli 当前可用能力](../../patchouli/README.md#当前实现)与[书库装配测试](../../../tests/unit/memory_library/test_library.py)
- [Workspace 读取视图与写入意图](../../workspace/read-view-and-write-intents.md)
