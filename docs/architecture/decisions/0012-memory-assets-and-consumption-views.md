---
title: ADR-0012 记忆资产与消费视图
status: accepted
owner: project
scope: memory-assets-and-consumption-views
decided_at: 2026-12-26
last_reviewed: 2026-12-26
---

# ADR-0012：记忆资产与消费视图

## Context

编译器曾让预检索和 MTP READ 共用正文长度上限。预检索截断长文后提示 Agent 主动读取，照做却仍然拿到同一段节选。提交 `6a0b5835` 让正式记忆的读取结果交付全文，保留了提示词里的截断。

## Rationale

找到资料和核实依据对信息完整性的要求不同。一份评测规范的摘要可能只写着“允许复用上次的推理结果”，正文还限定了“仅限离线调试，正式验收必须重新推理”。第一次运行只需要从摘要里找到这份规范。换一个模型做验收时，若只能接续上次的提示词，就读不到决定结果能否采用的那句话。

[项目愿景](../../VISION.md#31-持久化资产与临时上下文)希望知识可以跨模型和执行环境复用。每次运行都有自己的任务和预算，难以预知下次读者需要哪个细节。保留可重新取用的资料，才能让下一次运行重新选择。换模型后是否真能减少用户重述、继续有效使用旧知识，仍是[待验证的假设](../../VISION.md#41-可证伪的核心假设)。

## Decision

**跨执行周期复用记忆资产。** HiveMemory 保留可以独立查阅和修订的记忆。模型和执行环境可以更换。新的执行者应能在授权范围内重新取得所需资料，无须恢复前一个执行者的窗口、消息格式或运行状态。

**上下文是为本次任务编译的临时工作视图。** 同一份资料可以用索引帮助选择，用正文核实依据，再与其他材料组合。任务、可见范围和窗口预算决定本次交付什么。执行环境可以各自安排呈现方式，无须为每个模型维护一份独立演化的正文。

**呈现方式不决定正文。** 节选、压缩和重排只改变本次呈现。条件在节选中缺失，不能据此认定它已经失效。运行中发现规范有误，可以另行提出修订。只有修订正式生效，后续读者才会读到修改后的规范。

## Alternatives

**把上次展示的文本当作下次读取的来源。** 直接复用提示词可以省去取材和编排，也便于回放。但索引丢掉的条件无法靠重新排版恢复。以下示例只验证编译环节，给定已获准读取的 `MemoryAtom`，索引和读取结果分别从同一份原子生成。

```python
from hivememory.engines.memory_compiler import MemoryCompiler, MemoryCompileTarget as Target

compiler = MemoryCompiler()
index = compiler.compile(atom, Target.PROMPT_INDEX)

# 反例  编译器拒绝把索引产物当作源资料
# detail = compiler.compile(index, Target.READ_RESULT)

# 正例  直接从同一份原子取得完整读取结果
detail = compiler.compile(atom, Target.READ_RESULT)
assert index.memory_id == detail.memory_id == str(atom.id)
assert atom.payload.content in detail.text
```

**每个模型各自维护一份正文。** 这样可以预先适配不同窗口和格式，却要在规范修订时逐份同步。一次遗漏就可能让切换模型的用户得到过期规则。把差异留在消费视图里，修订只需针对原资料。

## Consequences

更换提示词模板或缩短窗口时，原资料仍可复用。代价是简短视图可能不足以支持判断，执行者需要再读取依据。复盘时也要区分资料里记录了什么和当时实际交付了什么，仅凭正文不能断言某次运行看到了全部条件。

## Status

Accepted（2026-12-26）。示例可用给定的记忆原子独立验证。重建分支的 [Patchouli](../../patchouli/README.md#当前实现) 尚未恢复正式记忆的检索与写入。

## Related documents

- [记忆编译器](../../../src/hivememory/engines/memory_compiler/compiler.py)与[编译测试](../../../tests/unit/engines/memory_compiler/test_compiler.py)
- [MTP 读取结果](../../../src/hivememory/agent_runtime/mtp/verbs/read.py)与 [MCP 读取结果](../../../src/hivememory/mcp_server/server.py)
