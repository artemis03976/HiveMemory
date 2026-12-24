---
title: Agent Alias Rename
status: todo
owner: project
scope: rename-a-saved-agent-alias-and-update-every-reference-at-once
code_paths:
  - frontend/src/components/AgentManagement.tsx
  - frontend/src/services/agentApi.ts
  - frontend/src/stores/chat/chatStore.ts
  - src/hivememory/memory_library/agent_profiles/store.py
  - src/hivememory/server/models/agent.py
  - src/hivememory/patchouli/services/agent_profiles.py
  - src/hivememory/server/routers/access.py
  - src/hivememory/workspace/sessions/service.py
related_docs:
  - ../frontend/management-views.md
  - ../workspace/identity-and-authorization.md
  - ../archive/plans/frontend-ui-and-entry-wiring.md
last_reviewed: 2026-12-07
---

# 保存后修改 Agent 别名，并实时更新所有引用

## 现状与证据

Agent 的标识 `agent_id` 是它的 Profile 文件名（[`AgentProfileStore`](../../src/hivememory/memory_library/agent_profiles/store.py)），创建后不可改；可以修改的 `title` 只是展示用的名字（[`AgentProfile`](../../src/hivememory/core/models/agent.py)）。`agent_id` 同时是 Agent 在系统中的引用：

- Profile 解析按 `agent_id` 读取 Profile 文件（[`AgentProfileFamiliar.resolve`](../../src/hivememory/patchouli/services/agent_profiles.py)）；
- Workspace 的访问登记以 `agent_id` 记录 Agent 的操作白名单（[`/actors/agents/{agent_id}`](../../src/hivememory/server/routers/access.py)），外部接入的来源以 `allowed_agent_ids` 声明可以代表哪些 Agent；
- 对话请求以 `agent_id` 指定执行的 Agent，前端把当前选择持久化在 `chat-store` 的 `currentAgentId` 中；
- 会话的每一轮记录产生它的 `agent_id`（[`sessions/service.py`](../../src/hivememory/workspace/sessions/service.py)）；
- CALL 以 `agent_id` 指定被调用的 Agent。

Agent 管理接口的更新请求没有 `agent_id` 字段，带上它时按未知字段拒绝（[`AgentUpdateRequest`](../../src/hivememory/server/models/agent.py)）；前端只在新建的草稿中可以填写 Agent ID，已保存的 Agent 只显示它。直接改 Profile 的文件名时，上述引用不会随之改变：访问登记与 `allowed_agent_ids` 仍指向旧的 `agent_id`，对话与 CALL 用旧的 `agent_id` 会解析失败。

## 影响

已保存的 Agent 只能改展示用的 `title`，不能改 `agent_id`；想换 `agent_id` 只能新建一个 Agent，再手工迁移访问登记与外部接入的声明。

## 完成条件

- owner 2026-11-11 决定：Agent 的标识保存后也要能修改，修改时引用实时更新；记为 Todo，未排期。
- [ ] 确定改名的入口与语义：由 root API 提供“改名”操作，在一次操作中改写 `agent_id`（即 Profile 文件名）并更新访问登记、接入声明与其他持久化的引用；旧 `agent_id` 是否短期保留、仍可解析，需要决定。
- [ ] 确定历史数据的处理：会话中已记录的 `agent_id`、记忆来源中的 Agent 标识是保留原值（如实记录当时的身份），还是随改名更新。
- [ ] 前端在已保存 Agent 上提供修改 Agent ID 的入口，成功后同步更新对话页的当前选择与 Agent 列表。
- [ ] 改名的权威测试放在 root API 一层，覆盖引用一并更新与 `agent_id` 冲突时拒绝。
