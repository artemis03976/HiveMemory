---
title: ADR-0007 基础能力、领域封装与上层组合
status: accepted
owner: project
scope: domain-capabilities-and-composition
decided_at: 2026-12-26
last_reviewed: 2026-12-26
---

# ADR-0007：基础能力、领域封装与上层组合

## Context

按上层用途逐个设计底层方法，新增用途就容易牵动存储。把操作拆得过细，又会让每个调用方都得知道怎样读写才正确。

## Decision

1. **领域语义决定基础能力。** 从数据对象和它支持的操作出发。去掉具体调用方，仍应能说清这项操作的含义。
2. **封装完整操作。** 若数据正确性依赖特定的检查和写入顺序，由维护该数据的组件封装这组步骤。
3. **判断具有唯一权威。** 同一事实或业务判断由一处裁定。各层仍可保护各自的不变量，例如领域组件判断能否接受重复提交，存储保证键唯一。
4. **结果能够继续组合。** 已取得的信息若仍有效、允许交付且下游需要，尽量随结果返回，避免丢弃后再读。
5. **优先组合已有能力。** 上层先用已有操作组织业务。若缺少必要的操作语义、无法保证一致性或组合代价过高，再考虑扩展底层。
6. **不同层次独立划分接口。** 各层按自身职责决定操作粒度、参数和结果，上层入口与底层方法无须逐一对应。

## Consequences

上层可以复用同一组操作，组合时也可能增加读写次数。若逐条读取开销过高，可以提供批量读取。评估封装时，看实际组合复用了什么、同一条规则变化时要改几处。

## Alternatives

**按用途增加读法。** 假设展示和统计需要记录簿中同一段记录，可见字段也相同，按用途拆分就会重复查询。

```python
# 反例
page = render(ledger.read_for_display(start, end))
totals = summarize(ledger.read_for_stats(start, end))

# 正例  共用查询结果，各自处理
entries = ledger.read_range(start, end)
page = render(entries)
totals = summarize(entries)
```

**只提供零散的读写步骤。** 假设记录簿按序编号，重复提交同一记录时沿用原序号。把查重和编号交给调用方，每个写入入口都得实现这条规则。

```python
# 反例
if not ledger.contains(entry.id):
    ledger.insert(ledger.last_number() + 1, entry)
number = ledger.get(entry.id).number

# 正例  记录簿处理重复提交，直接返回实际序号
number = ledger.append(entry)
```

## Status

Accepted（2026-12-26）。

## Related documents

- [ADR-0001：数据的可变性、写入权与边界交付](./0001-data-model-mutability-and-boundary-projection.md)
- [ADR-0002：全局唯一身份与按需并发保护](./0002-unique-identities-and-minimal-concurrency.md)
