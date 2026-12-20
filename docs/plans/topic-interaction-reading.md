---
title: 话题原始交互的阅读
status: draft
owner: patchouli
scope: topic-interaction-reading
depends_on: []
code_paths:
  - src/hivememory/core/models/topic.py
  - src/hivememory/core/models/interaction.py
  - src/hivememory/patchouli/application/topic_management_service.py
  - src/hivememory/patchouli/contracts/public_routes.py
  - src/hivememory/workspace/capability/actor/memory.py
  - src/hivememory/workspace/capability/backing.py
  - src/hivememory/workspace/resolution/memory.py
  - src/hivememory/engines/memory_compiler/handlers/topic.py
  - src/hivememory/mcp_server/server.py
  - src/hivememory/agent_runtime/mtp/verbs/read.py
  - src/hivememory/prompts/compilation.py
related_contracts:
  - docs/patchouli/README.md
  - docs/contracts/mcp.md
  - docs/contracts/mtp.md
  - docs/workspace/read-view-and-write-intents.md
last_reviewed: 2026-12-20
---

# 话题原始交互的阅读

**只给 Agent 一个获准阅读的话题句柄，即使三层记忆和检索都关闭，它也能自行浏览历史，找到一轮交互，核对当时的原话和工具结果。**

## 1. 中断前拿到测试结果了吗

Agent 在新会话接手评测 A。话题有 28 轮，最近三轮都没说清楚测试的结局。它只知道话题标识，不知道该看哪一轮。假设第 24 轮只有一次工具调用，没有用户消息和助手回复。工具执行成功，返回的报告却说 B 组测试失败，随后这一轮被取消。只看最近几轮或问答节选都会漏掉这份依据。

按开发线提交 `ca19fbfc` 核对，[话题系统](../patchouli/README.md#35-读取话题概况增量与按位置回读)能查概况、按位置回读整轮原文。[选中话题的公开读取](../../src/hivememory/patchouli/application/topic_management_service.py)只取最近若干轮。[Workspace](../../src/hivememory/workspace/capability/backing.py) 仍按旧签名索取完整的 `TopicData`，[话题句柄的渲染](../../src/hivememory/engines/memory_compiler/handlers/topic.py)也要从进展条目推算原文范围。即使补上最近轮数，Agent 仍无法指定要查的历史位置。

用上述样本在临时话题库中回读，第 24 轮的最终回复节选为空。按位置读第 23～25 轮能取得原事件及其结果，追加第 29 轮、换出再重启也不改变这段材料。这个对照只验证了 Patchouli 内部按范围取材，前台还缺少从句柄走到这段原文的途径。

## 2. 从话题找到原文

沿用 [MCP 的 `memory_read`](../contracts/mcp.md#31-读话题句柄) 和 [MTP 的 READ](../contracts/mtp.md)，让读者从 `topic:<id>` 进入同一条时间线。

- **看概况。** 交付可辨认话题的元信息、已接收轮数和最近交互的节选。空话题说明还没有交互。已确认归属但尚未交回的这一轮不计入历史。
- **向前后浏览。** 读者能按话题内的位置查看一段紧凑的交互节选，凭轮号、结局和工具调用线索判断该展开哪里。浏览直接使用已保存的事件，不生成摘要或另存目录。
- **核对原文。** 按单轮或连续范围展开，保留原轮号、原事件序号和调用与结果的联系。每次交付都受展示预算限制，标明历史资料、实际展示范围、省略处和继续读其他轮次的位置。单轮过大时明示内容截断。未记录结果、工具失败和整轮中断要能分辨。

**话题池只表达近期注意范围，普通换出不影响历史阅读。** `topic:<id>` 始终指向同一条话题时间线。其他会话把 A 挤出话题池后，读者仍可用原句柄查看概况、浏览和展开原文。A 在池外收到的新交互也能读到，先前记下的轮号仍指向原来的交互。

句柄只用于定位。每次读取都要通过 `memory.read` 授权，交付前核对 Workspace 归属与可见性。读具体句柄不路由、不刷新访问、不换入话题、不触发加工。只有支持当轮信息的 MCP 请求读 `topic:current` 时，才在授权后按已有规则为本轮确定话题，再按真实句柄读取。工具说明和前台提示要能让 Agent 知道可以读话题，不连带宣告中期检索或写入可用。

## 3. 怎样独立验证

1. 关闭短期记忆，不装配中期、长期与检索。经真实操作入口只给出 A 的句柄与第 1 节的问题。读者能从末尾往前找到第 24 轮，再读第 23～25 轮，核实工具、测试与整轮各自的结局。记录为此翻了几轮、哪里重复读、是否误把节选当成全文。
2. 追加第 29 轮并重启。最近交互随之变化，原先指定的第 23～25 轮仍指向相同材料。检查空话题、越界、单轮超长、读取失败及普通换出后的结果。无权与跨 Workspace 请求不泄露内容或话题是否存在。
3. 用静态检查核对 Workspace 与 Patchouli 公开读取契约的参数和返回值，使用真实话题库验证从句柄到原文的调用链。局部回读不加载整条历史，不改变话题池顺序。

本次只解决[已知话题内的原文阅读](../ideas/topic-system.md#63-从话题概况到一轮原文候选)。不做话题发现、词法或语义检索、单个事件内部的分页、进展目录、跨层选材或检索使魔重构。不改变原文存储、话题归属和生命周期，不开放手动退役或丢弃的话题。具体的范围写法和展示预算留在设计时确定，已有的 `#<n>` 仍指进展编号。

## 阻塞问题

没有。
