---
title: Legacy Architecture
status: current
owner: project
scope: superseded-architecture
last_reviewed: 2026-12-29
---

# Legacy Architecture

本目录保存已经被当前系统边界替代的历史架构总纲和架构演进材料。历史文档不得作为当前实现依据；仍然有效的事实和决策必须先合并到当前架构文档或 ADR。

## Patchouli 重建前

以下文档取自 `1350ccb5`，即 `4792dd0c` 拆除旧实现之前的版本。保留当时的机制、例子和失败边界，按当时的仓库路径核对代码与测试。它们不说明重建分支的可用能力，现状从 [Patchouli](../../patchouli/README.md) 进入。

- [系统总览](./patchouli/overview.md)与[书库](./patchouli/memory-library.md)记录旧装配、资源与启停关系。
- [短期记忆](./patchouli/short-term-memory.md)与[感知](./patchouli/perception.md)记录话题池、折叠、沉淀与交互摄入。
- [记忆生成](./patchouli/generation.md)与[来源资料](./patchouli/artifacts.md)记录提取、修订、合并和版本写入。
- [检索](./patchouli/retrieval.md)、[材料编译](./patchouli/memory-compiler.md)与[生命周期](./patchouli/lifecycle.md)记录旧读取、视图和维护机制。

## 已归档材料

- [System Architecture v2.0](./SystemArchitecture_v2.0.md)：早期 Patchouli 三位一体与冷热路径重构；
- [System Architecture v3.0](./SystemArchitecture_v3.0.md)：Patchouli OS、MTP 与内核运行时草案；
- [System Architecture v4.0](./SystemArchitecture_v4.0.md)：System / Patchouli / Alice 分层的阶段性总纲；
- [Router to Application Service Refactor](./SystemArchitecture_v4_RouterToApplicationService_Refactor.md)：已实施的 router 收口记录。
- [Architecture Evolution Redirect](./evolution-index.md)：迁移前旧 evolution 目录的退役入口。

当前依据：[系统架构概览](../../architecture/overview.md)、[系统边界](../../architecture/boundaries.md)和[子系统公共契约](../../contracts/subsystem-contracts.md)。
