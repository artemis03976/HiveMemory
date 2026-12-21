---
title: 记忆层的开关与记忆加工的暂停
status: draft
owner: patchouli
code_paths:
  - src/hivememory/patchouli/runtime/core.py
  - src/hivememory/patchouli/runtime/route_bindings.py
  - src/hivememory/patchouli/system.py
  - src/hivememory/workspace/process/runner.py
  - src/hivememory/workspace/capability/actor/memory.py
  - src/hivememory/workspace/resolution/memory.py
  - src/hivememory/system/application/readiness_service.py
  - src/hivememory/prompts/compilation.py
last_reviewed: 2026-12-20
---

# 记忆层的开关与记忆加工的暂停

本计划处理中期记忆的启停、跨层暂停加工，以及调用方如何得知哪些能力可用。关闭中期记忆时，实例无需创建中期基础设施。只暂停加工时，需要分别说明进展写作、沉淀、记忆生成与 Agent 主动写入如何停止，以及哪些已有资料仍可读。两种情况下都要照常接收交互，保留已接纳的工作。

按 2026-12-17 的开发分支提交 `58bcd0ad` 核对，[运行时](../../src/hivememory/patchouli/runtime/core.py)未装配中期与生成，[局部路由](../../src/hivememory/patchouli/runtime/route_bindings.py)也未挂载这些能力。调用方遇到未注册的路由，没有相应的启停配置和统一说明。

一层关闭时，受影响的调用方各有需求。[任务进程](../../src/hivememory/workspace/process/runner.py)和[提示词](../../src/hivememory/prompts/compilation.py)要判断预检索和离线提示，[就绪检查](../../src/hivememory/system/application/readiness_service.py)要判断是否等待推理模型。[actor API](../../src/hivememory/workspace/capability/actor/memory.py) 的写入与更新和管理页的沉淀操作依赖记忆加工，[引用解析](../../src/hivememory/workspace/resolution/memory.py)面对的原始交互、进展和中期记忆却可能分别可读。逐个调用方补判断会让开关散落各处，也会让新接入的链路跟着变复杂。

完成后，使用者能以配置关闭中期记忆或暂停记忆加工，各入口明确说明哪些操作还能用，恢复后能接续已接纳的工作。

短期记忆自身的启动配置、停用时保留进展、重新启用后接续加工，均由短期记忆独立完成。本计划不定义第二个短期开关，也不要求单层启停先具备通用框架。各层自身的重新设计、旧资料的迁移与故障时自动切换配置均在范围外。

## 候选设计

- **候选：中期记忆的启用配置。** 新增 `patchouli.mid_term_enabled`，默认 `true`，只决定是否装配中期记忆。关闭时不创建记录库、Qdrant 客户端、索引、嵌入与重排模型，不启动预热、对账与维护；Profile、会话、附件、路由与命名仍可用，Profile 解析不依赖检索使魔。组合根把同一个启用值交给 Patchouli 与任务进程，关闭时任务进程不预检索；单次请求的 `enable_memory_retrieval` 只能进一步关闭预检索。“启用”是配置，存储可用性是运行时健康，两者分开表达。
- **候选：关闭的能力明确拒绝。** 中期访问经授权后以 `ResourceUnavailableError`（`mid_term_disabled`）拒绝，不返回空库或零命中。没有装配的能力在局部路由上统一由一个拒绝处理器回应，应用服务不判断配置。错误投影为关闭中期、暂停生成与暂停进展分别放行安全原因，并附说明。
- **候选做法是暂停写入后继续交付可读的资料。** WRITE 与 UPDATE 在授权之后、解析基础记忆、派发话题、意图登记、缓存失效与任务提交之前，以 `memory_generation_disabled` 拒绝，不返回 ACK、pending alias 或任务标识，未经授权仍返回原拒绝。MCP 与 MTP 说明本实例暂停生成，工具说明与 Agent 提示同步，不引导模型立即重试。话题原文与短期进展分别按权限和实际可读性处理。即使短期停用，仍能核对获准查阅的原文。核实不了的写入句柄在逐项解析中标为暂不可读。普通记忆照常交付，没有可交付项时整次不可用。任务管理、手动沉淀与丢弃明确不可用，不改动原文。
- **候选：已接纳的工作留在原处。** 暂停期间不读回、不保存、不清理写入意图登记、待生成工作、任务历史与拒绝文件，重复启停后字节不变。旧的写入句柄无法核实时提示暂不可读，不伪造已结算或已过期；正式 alias 的解析优先于按句柄前缀判断。暂停期间新增的原文不记为已经处理。

## 阻塞问题

### memory-layer-pluggability：记忆层怎样才算可以插拔

一层关闭时，调用方要么各自判断配置，要么在调用后处理统一的不可用错误，要么先查询哪些层可用。各层正在重新设计，层与层的边界也会变化。

- **在 Patchouli 的路由层统一回应。** 配置只决定装配，没有装配的能力由同一个拒绝处理器回应，调用方按错误处理。改动集中在 Patchouli，但每个调用方仍要先调用、再识别这种错误，任务进程每轮都会撞上一次。
- **公开哪些层已经装配。** 调用方（任务进程、提示词、就绪检查）先查询再决定是否调用。调用方各多一个分支，却能在调用前说明原因，也能显示在前端。
- **等各层边界稳定后再统一处理。** 允许各层按自己的实际需要独立启停，先保留中期断开装配的做法，跨层状态如何传递留到各层职责清楚后再定。
