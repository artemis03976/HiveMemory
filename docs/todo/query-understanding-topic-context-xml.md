---
title: 查询分析的话题背景改用 XML 分块
status: todo
owner: gateway
scope: query-understanding-topic-context-xml-blocks
code_paths:
  - src/hivememory/engines/gateway/query_understanding.py
  - src/hivememory/prompts/gateway.py
  - src/hivememory/i18n/prompts.py
related_docs:
  - docs/gateway/analysis.md
last_reviewed: 2026-12-05
---

# 查询分析的话题背景改用 XML 分块

查询分析读到的话题背景仍是逐行的纯文本，标签写死为英文；同一个提示词中的会话最近几轮，以及话题路由的候选话题，都已经是 XML 元素。

## 问题与证据（2026-12-05）

路由到已有话题时，查询分析的 system 提示词带上这个话题的辅助背景（[Gateway 分析](../gateway/analysis.md)第 4 节）。`QueryUnderstandingEngine._render_topic_context` 把它渲染成逐行的纯文本，填在中文模板的“【所属话题上下文】”或英文模板的“[Routed Topic Context]”之下：

- 第一行是话题标题，第二行是话题摘要，都没有标签；
- 最近一条进展记录写成 `latest progress: …`，交互记录最近几轮写成 `user: …` 与 `assistant: …`；
- 这三个标签不随语言设置，中文设置下照样是英文；
- 正文不转义。

同一个提示词中，会话最近几轮渲染为 `<session_recent_turns>` 中的 `<turn>` 元素（`render_session_turns`、`render_turn_body`）；话题路由的候选话题是带 `id`、`title` 属性的元素，子元素是 `<summary>`、`<latest_progress>` 与 `<last_turn>`，正文转义。

## 影响

- 中文设置下，查询分析的提示词混着英文标签。
- 同一个话题在路由与查询分析中写法不同，一轮交互在会话块与话题背景中写法也不同。
- 逐行的标签分不清边界：回复中以 `user:` 开头的一行，读起来就像另一轮的开始。会话最近几轮改用 XML 元素、正文转义，就是为了避免会话内容里类似标签的文字打乱分块。

## 完成条件

- 话题背景渲染为 XML 元素，写法与话题路由的候选话题相同：标识与标题是属性，话题摘要、最近一条进展记录与最近几轮各是子元素，每一轮的用户消息与回复用 `render_turn_body` 生成，正文转义；不再有写死的语言标签；
- 中英文两份查询分析模板改为说明这个块，外层元素写在模板里，块内没有内容时的写法与其他块一致；
- 渲染在提示词渲染的单元测试中覆盖；
- [Gateway 分析](../gateway/analysis.md)中查询分析的话题背景与消息结构的描述随之更新。
