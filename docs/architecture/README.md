---
title: Architecture
status: current
owner: system
scope: architecture-index
last_reviewed: 2026-12-26
---

# Architecture

本目录只索引当前生效的总体架构、系统边界、数据模型和架构决策。这里的文档不仅说明组件如何连接，也应保存边界为何形成、状态为何这样分配，以及评审新改动时应检查哪些设计矛盾。架构演进材料已经退出当前设计入口。

## 当前设计

- [系统架构概览](./overview.md)：组合根、三个子系统、主动链路与 Import Bus、启停顺序；
- [短期记忆](./short-term-memory.md)：话题怎样接收交互、记下进展、沉淀与退役、折叠，以及读回前台；
- [系统边界与所有权](./boundaries.md)：职责、状态所有权、依赖方向与禁止越界；
- [数据模型与可变性边界](./data-model.md)：MemoryAtom 语义结构、模型角色、冻结深度、受控可变与边界投影；
- [架构决策记录](./decisions/README.md)：长期有效的设计决策及其理由。

## 相关入口

- [Workspace](../workspace/README.md)：身份坐标、访问边界、能力层、任务进程与资源归属的当前设计（子系统文档包）
- [跨子系统契约](../contracts/README.md)
- [项目总览](../PROJECT.md)
- [开发路线图](../ROADMAP.md)
- [工程规范](../governance/README.md#工程规范)涵盖组件设计、数据模型、交付和可靠性等通用问题。
- [历史架构](../archive/legacy-architecture/README.md)
