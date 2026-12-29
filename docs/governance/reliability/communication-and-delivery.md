---
title: 调用、通知与完成确认
status: governance
owner: project
scope: communication-delivery-confirmation-and-cancellation
last_reviewed: 2026-12-28
---

# 调用、通知与完成确认

假设要把一份报告交给存储服务。如果没有任何人收到消息，调用方还能向用户报告成功吗？保存报告需要服务确认，刷新最近浏览列表可以只发通知。两件事即使经过同一条总线，失败的后果也不同。

## 谁要对结果负责

- **调用**用于取得数据、确认完成或传递失败。要求另一方完成的步骤，由调用方等待约定的结果。通过总线协作时用 RPC。
- **通知**由掌握事实的一方在事实成立后发出。没有订阅者或某个订阅者失败，已经成立的结果仍然有效。需要特定接收者成功才能继续时，使用显式调用。
- **观测**供人或工具还原经过。日志和 `RuntimeEvent` 的缺失、重复或延迟不改变业务结果，不能据此推进状态或判定写入成功。

```python
# 反例  发出通知后就声称保存成功
async def save(bus, report):
    await bus.publish("report.save_requested", report)
    return report.id

# 正例  假设保存操作成功返回时已写成，通知只报告这个事实
async def save_and_notify(bus, report):
    saved = await bus.request(SAVE_REPORT, report)
    await bus.publish("report.saved", saved.id)
    return saved.id
```

[总线](../../components/runtime-and-bus.md#1-globalsystembus)会等待通知回调。即使 `publish` 正常返回，也可能没有订阅者，或回调出错后只留下了日志。

## 一次返回确认了什么

接收方只能确认自己已经完成的步骤。交付结果时，用调用方能据以行动的事实表达成功。

例如，[工作队列](../../../src/hivememory/components/work_queue/queue.py)的 `submit_many` 正常返回只表示这一批已经登记，不返回收据或句柄。执行结局由领取工作的一方记录；交还也不等于业务成功，处理完的失败同样正常交还。即使处理已经完成，能否据此宣称持久化，仍取决于写入方的承诺。同步完成的操作可以直接返回最终结果，无须额外设计收据和查询接口。

## 停止等待与取消工作

调用方超时或断开，只能说明它没有等到结果。工作是否继续、还能否取消、已经写成的部分怎样处理，由持有工作状态的一方决定。取消等待不能推导出写入已撤销，发出取消请求也不能推导出对方已经停止。

结果无法确认时，如实交付已知进度。再次执行可能重复写入的操作前，按[幂等与重试约定](./idempotency-and-retry.md)核对。观测数据的记录方式见[日志与运行时事件](../observability/logs-and-events.md)。
