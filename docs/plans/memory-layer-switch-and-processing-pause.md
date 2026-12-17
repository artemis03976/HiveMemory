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
last_reviewed: 2026-12-16
---

# 记忆层的开关与记忆加工的暂停

owner 希望能主动关闭某一层记忆（先是中期记忆，之后是其余各层），也能暂停记忆加工（进展写作、沉淀、记忆生成与 Agent 的主动写入），而交互照常接收、已接纳的工作不丢失。记忆系统重设计期间，开发分支只用断开装配做到这一点：[运行时](../../src/hivememory/patchouli/runtime/core.py)不调用中期与生成的装配，[局部路由](../../src/hivememory/patchouli/runtime/route_bindings.py)不挂载它们，调用方各自报错。这不是开关：没有配置可以打开或关闭，调用方看到的也只是没有处理的错误。

一层关闭时，用到它的地方分散在各处：[任务进程](../../src/hivememory/workspace/process/runner.py)要解析 Profile、读取存储可用性、做预检索；[提示词](../../src/hivememory/prompts/compilation.py)按存储可用性注入离线提示；[就绪检查](../../src/hivememory/system/application/readiness_service.py)等待推理模型；[actor API](../../src/hivememory/workspace/capability/actor/memory.py) 的写入与更新、[引用解析](../../src/hivememory/workspace/resolution/memory.py)的话题句柄，以及管理页的记忆、任务与沉淀操作，都依赖中期或记忆加工。逐个调用方补判断会让开关散落各处，也会让新接入的链路跟着变复杂。

做完以后，即使后续计划都不实施，使用者能以配置关闭中期记忆或暂停记忆加工：实例不创建这一层的基础设施，每个调用方看到的行为都有定义、可以说明，已接纳的工作原样保留，重新打开后接着用。

这次不处理各层自身的重新设计、旧资料的迁移，以及故障时自动切换配置。

## 候选设计

以下是曾经写定、后来随实现回撤的设计，作为候选保留，按阻塞问题的结论调整。

- **候选：中期记忆的启用配置。** 新增 `patchouli.mid_term_enabled`，默认 `true`，只决定是否装配中期记忆。关闭时不创建记录库、Qdrant 客户端、索引、嵌入与重排模型，不启动预热、对账与维护；Profile、会话、附件、路由与命名仍可用，Profile 解析不依赖检索使魔。组合根把同一个启用值交给 Patchouli 与任务进程，关闭时任务进程不预检索；单次请求的 `enable_memory_retrieval` 只能进一步关闭预检索。“启用”是配置，存储可用性是运行时健康，两者分开表达。
- **候选：关闭的能力明确拒绝。** 中期访问经授权后以 `ResourceUnavailableError`（`mid_term_disabled`）拒绝，不返回空库或零命中。没有装配的能力在局部路由上统一由一个拒绝处理器回应，应用服务不判断配置。错误投影为关闭中期、暂停生成与暂停进展分别放行安全原因，并附说明。
- **候选：暂停写入时调用方能看到什么。** WRITE 与 UPDATE 在授权之后、解析基础记忆、派发话题、意图登记、缓存失效与任务提交之前，以 `memory_generation_disabled` 拒绝，不返回 ACK、pending alias 或任务标识，未经授权仍返回原拒绝。MCP 与 MTP 说明本实例暂停生成，工具说明与 Agent 提示同步，不引导模型立即重试。话题句柄与核实不了的写入句柄在逐项解析中标为暂不可读，普通记忆照常交付；没有可交付项时整次不可用。任务管理、手动沉淀与丢弃明确不可用，不改动原文。
- **候选：已接纳的工作留在原处。** 暂停期间不读回、不保存、不清理写入意图登记、待生成工作、任务历史与拒绝文件，重复启停后字节不变。旧的写入句柄无法核实时提示暂不可读，不伪造已结算或已过期；正式 alias 的解析优先于按句柄前缀判断。暂停期间新增的原文不记为已经处理。

## 阻塞问题

### memory-layer-pluggability：记忆层怎样才算可以插拔

一层关闭时，调用方要么各自判断配置，要么在调用后处理统一的不可用错误，要么先查询哪些层可用。各层正在重新设计，层与层的边界也会变化。

- **在 Patchouli 的路由层统一回应。** 配置只决定装配，没有装配的能力由同一个拒绝处理器回应，调用方按错误处理。改动集中在 Patchouli，但每个调用方仍要先调用、再识别这种错误，任务进程每轮都会撞上一次。
- **公开哪些层已经装配。** 调用方（任务进程、提示词、就绪检查）先查询再决定是否调用。调用方各多一个分支，却能在调用前说明原因，也能显示在前端。
- **等各层重新设计后，按新的层边界定义开关。** 现有链路暂不加开关，重设计期间继续以断开装配代替。
