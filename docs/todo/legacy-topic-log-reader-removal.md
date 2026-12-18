---
title: 日常实例迁移旧话题日志之后删除 Lab 中的旧日志读取
status: todo
owner: patchouli
scope: legacy-topic-log-reader-removal
code_paths:
  - src/hivememory_lab/legacy/topic_log.py
  - src/hivememory_lab/replay/short_term.py
  - tests/unit/hivememory_lab/legacy/test_topic_log.py
related_docs:
  - docs/plans/topic-log-migration.md
  - docs/architecture/short-term-memory.md
last_reviewed: 2026-12-18
---

# 日常实例迁移旧话题日志之后删除 Lab 中的旧日志读取

## 问题与证据

旧版本把每个话题保存为一条只追加的日志（话题根目录下的 `.jsonl` 文件）。生产代码已经不读写这种日志：话题系统发现根目录下留有旧日志时拒绝启动，不解码。解码旧日志、回放成 `TopicData` 的代码只留在 Lab 的 [`hivememory_lab/legacy/topic_log.py`](../../src/hivememory_lab/legacy/topic_log.py)，供离线迁移旧日志使用；[Lab 短期回放](../../src/hivememory_lab/replay/short_term.py)也借用其中的记录与套用函数，组装回放中的话题。

日常实例仍保存着旧日志，迁移到话题时间线之前不能删除这份读取。

## 影响范围

Lab 中多一份只为迁移保留的旧格式代码与测试；Lab 短期回放依赖它组装上一个基线的话题读取值。

## 完成条件

- 日常实例的旧话题日志已经迁移到话题时间线并核对；
- 删除 `hivememory_lab/legacy/topic_log.py` 与它的测试，Lab 短期回放改为不依赖旧日志的记录组装话题；
- 文档中指向旧日志读取的说明同步删除。

## 追踪

- [旧话题日志迁移](../plans/topic-log-migration.md)
- [短期记忆](../architecture/short-term-memory.md#7-保存与重启)第 7 节
