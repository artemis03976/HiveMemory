---
title: TopicSnapshot 的解构与消费者适配
status: draft
owner: patchouli
scope: topic-snapshot-decomposition
depends_on:
  - docs/plans/short-term-memory-reading.md
code_paths:
  - src/hivememory/core/models/topic.py
  - src/hivememory/patchouli/application/topic_management_service.py
  - src/hivememory/patchouli/contracts/public_routes.py
  - src/hivememory/gateway/context.py
  - src/hivememory/engines/gateway/topic_router.py
  - src/hivememory/workspace/capability/root/topic.py
  - src/hivememory/server/routers/topics.py
  - src/hivememory/server/models/topic.py
  - frontend/src/services/topicApi.ts
  - frontend/src/components/memory/TopicPool.tsx
  - src/hivememory_lab/eval/history_import.py
related_contracts:
  - docs/architecture/data-model.md
  - docs/contracts/routes-and-events.md
  - docs/contracts/subsystem-contracts.md
  - docs/gateway/analysis.md
related_ideas:
  - docs/ideas/memory-read-side.md
last_reviewed: 2026-12-21
---

# TopicSnapshot 的解构与消费者适配

## 1. 列出话题池时，要读多少进展

话题 A 已收到 14 轮交互，写成的 3 条进展覆盖至第 13 轮。Gateway 准备路由候选时只需第 3 条。话题池列表要显示“3 条进展”，点开 A 才需要看三条全文和第 14 轮的节选。第 14 轮即使已排队，在第 4 条写成前仍算未整理。

目前 [Gateway](../../src/hivememory/gateway/context.py) 和 [Workspace 管理入口](../../src/hivememory/workspace/capability/root/topic.py)共用 [`patchouli.public.topic.list_active`](../contracts/routes-and-events.md#24-patchouli-tasks--profiles--topics--readiness)。[话题应用服务](../../src/hivememory/patchouli/application/topic_management_service.py)已按池中顺序取回概况和末轮，但 [`TopicSnapshot`](../../src/hivememory/core/models/topic.py) 仍沿用旧 `TopicData` 的整份进展记录、未整理轮次和沉淀状态等字段，开发线上这些字段留空。

直接填回整份记录，每次路由都要读完池中所有话题的进展。只往 `progress_record` 填入末条，[话题池](../../frontend/src/components/memory/TopicPool.tsx)和 [Lab](../../src/hivememory_lab/eval/history_import.py) 又会按数组长度把 3 条算成 1 条。**把活跃话题列表和单个话题详情分开交付，让列表取材量与历史进展条数无关。**

## 2. 同一组基础能力，按两种用途组装

按 [Patchouli 的组装原则](../patchouli/README.md#公开结果由谁组装)，应用服务在授权范围内经局部总线查询话题概况、按位置读取交互、按编号范围读取已写成的进展，组装只读结果。话题使魔、短期使魔和运行时都不增加面向路由、页面或导出的专用方法。

| 用例 | 取材范围 | 交付内容 |
|---|---|---|
| 列出活跃话题 | 按池中顺序取得概况，每个非空话题至多取末轮和末条进展 | 话题标识与归属、标题、摘要、交互轮数、最近写入时间、末轮节选、进展条数和末条正文 |
| 查看单个话题 | 按标识取概况，读取该话题的完整进展、末轮及未整理部分最近至多 3 轮 | 话题概况、末轮对话与所用模型、逐条进展及其原文坐标、未整理轮数与节选 |

- **条数与覆盖位置分开。** 进展从 1 连续编号，末条的 `entry_number` 就是条数。末条的 `last_position` 才是已整理到的交互位置。第 3 条覆盖第 9～13 轮时，详情据此算出还有 1 轮未整理。全部覆盖后，列表仍保留末轮节选。
- **区分空记录与不可用。** 短期库可读但尚无进展时，条数为 0，已收到的交互均未整理。短期记忆不可用时仍可读话题自身的资料，进展条数与未整理范围均未知。读取故障保留诊断，不用空记录掩盖。累计 token 与中期沉淀状态不从进展推算。
- **保留末轮的两种表达。** 路由用[最后一条助手消息](../../src/hivememory/core/models/interaction.py)的节选，详情中的回复保留该轮按顺序拼接的全部助手正文。空话题没有末轮，后台唤醒的一轮可以没有用户消息。

## 3. 消费者怎样切换

**公开模型与 HTTP 形态（候选）。** 保留 `list_active`，将 `TopicSnapshot` 收缩为列表项，用 `progress_count` 与 `latest_progress` 明示条数和末条正文。单个话题详情由应用服务另行组装为 `TopicDetail`。管理入口以 `GET /api/v1/topics` 取列表，以 `GET /api/v1/topics/{topic_id}` 取详情。

收缩现有响应属于[契约变更](../contracts/subsystem-contracts.md#9-兼容与变更)，公共路由、模型、调用方、契约测试与说明须一并迁移，不能沿用“完整记录”的字段交付局部内容。

| 消费者 | 迁移后应保持的行为 |
|---|---|
| [Gateway 话题路由](../../src/hivememory/engines/gateway/topic_router.py) | 直接从列表取末条正文，自行节选。保留候选次序、空话题筛选和指定话题校验。查询分析继续用 `TopicRecentInteractions` 读取选中话题的背景。 |
| [Workspace](../../src/hivememory/workspace/capability/root/topic.py) 与 [HTTP](../../src/hivememory/server/routers/topics.py) | 管理请求分别经 root API 授权。HTTP 只转换响应。[条目转换](../../src/hivememory/server/models/topic.py)直接使用编号和起止位置，单独读到第 3 条也能表示第 9～13 轮，无须由上一条反推。 |
| [前端](../../frontend/src/services/topicApi.ts) | 会话标题、选择器和话题池列表共用列表项。[副标题](../../frontend/src/utils/topicPool.ts)优先用末条正文，缺少时用话题摘要。只为选中的话题读取详情，切换话题后不能沿用上一项的记录。 |
| [Lab 历史导入](../../src/hivememory_lab/eval/history_import.py) | `turns.jsonl` 从每轮观察到的列表取条数。`topics.jsonl` 按[导出约定](../help/history-import.md#7-结果)保留每个话题最后一次在池中读到的完整进展，以当次可见的末条编号为界。后续观察到它已换出，只更新驻留标志，保留上次的正文与观察时点。 |

[Lab 实例](../../src/hivememory_lab/instance.py)遍历池中话题时只取标识，沿用列表即可。旧的 `TopicData.to_topic_snapshot()` 已无生产调用方，可随迁移清理其投影。[旧日志回读](../../src/hivememory_lab/legacy/topic_log.py)仍应能还原原有数据，直接核对还原结果即可。

## 4. 怎样验证

1. A 的第 4 条写成后，列表条数从 3 变成 4，Gateway 读到新的末条。详情能读到全部 4 条，未整理轮数从 1 变成 0。进展继续增长时，列表仍只取每个话题的末条。
2. 分别验证短期停用与库为空。两个 Workspace 使用相同话题标识时，列表和详情都只交付获准读取的材料。
3. 另一次导入中，A 在只有 3 条进展时换出，随后才写成第 4 条。导出中 A 不再驻留，仍只有前 3 条全文。

本次不改变话题池换入换出、路由算法、进展生成与存储、中期记忆装配或 Agent 的原文阅读。面向 Agent 的组合交付、工具句柄、预算和续读仍在[记忆读取链路](../ideas/memory-read-side.md#36-这次交付之后读者能请求什么)中讨论。

## 阻塞问题

没有。
