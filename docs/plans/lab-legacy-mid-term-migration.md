---
title: 用 Lab 离线迁移旧中期记忆
status: draft
owner: lab
scope: lab-legacy-mid-term-migration
depends_on: []
code_paths:
  - src/hivememory_lab/legacy/
  - src/hivememory/memory_library/mid_term/
last_reviewed: 2026-12-22
---

# 用 Lab 离线迁移旧中期记忆

## 1. 哪些备份需要转换

在 SQLite 接管中期记录之前，活跃记忆的完整原子保存在 Qdrant 点的 payload 中，休眠记忆另存于冷归档。仅恢复其中一处会漏掉另一处。旧开馆流程把两处资料合入 SQLite 后，还会把原集合中的完整原子改写成索引投影，无法安全地在唯一的备份上重跑。

**由操作者在 Lab 中显式选择冻结副本，将两处资料导入一份新的 SQLite 中期库，核对后再决定是否启用。** 已有完整 SQLite 记录的备份直接以记录库为准，无须重做这次转换。仅剩索引投影时，不能从向量或投影推造正文。

## 2. 在副本上怎样核对

沿用 [Lab 的旧资料读取边界](../../src/hivememory_lab/legacy/)。可从提交 `1c42c0d7` 的 `src/hivememory/memory_library/mid_term/migration.py` 和 `tests/unit/memory_library/mid_term/test_migration.py` 核对旧格式、重复记录和别名冲突的处理。旧资料的识别与转换只在 Lab 中执行，后端不导入 Lab，正常开馆不依赖迁移工具或迁移标记。

- 从冻结的 Qdrant 副本读取完整原子，从 `archive_index.json` 和对应的 JSON 或压缩文件读取休眠原子与归档时间。旧路径只在副本内解析。按原有 schema `"2.1"` 校验归属，不初始化、重写或重建源集合。
- 按用户、Workspace 和记忆 ID 合并两处重复记录。沿用版本较高、更新时间较晚、仍相同时保留活跃记录的顺序。列出来源计数、重复取舍、目标活跃数与休眠数，能按原归属和 ID 从[目标记录库](../../src/hivememory/memory_library/mid_term/)读回正文、版本、状态和归档时间。
- 目标与源隔离，不覆盖已有库。以一条活跃、一条休眠和一条两处重复的样本验证导入与重跑。遇到缺失的归档文件、无法解码的记录、归属冲突或同一 Workspace 的活跃别名冲突时，报告对应来源和原因，不交付半成品。成功与失败都要核对源副本未变。

本次只交付可独立核对的记录库。目标索引可从活跃记录另行重建。不开启线上中期记忆，不切换日常实例，不转换话题日志、Profile、Artifact 或生成任务。

## 阻塞问题

没有。
