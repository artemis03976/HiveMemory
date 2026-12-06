---
title: 查询分析的提示词命中前缀缓存
status: todo
owner: gateway
scope: query-understanding-prompt-prefix-cache
code_paths:
  - src/hivememory/engines/gateway/query_understanding.py
  - src/hivememory/prompts/gateway.py
  - src/hivememory/i18n/prompts.py
  - src/hivememory/gateway/analysis/resolver.py
related_docs:
  - docs/gateway/analysis.md
last_reviewed: 2026-12-06
---

# 查询分析的提示词命中前缀缓存

查询分析的 system 提示词把每轮都变的材料排在固定规则之前，两轮之间相同的前缀只有开头一段说明，固定规则命不中提供商的前缀缓存；它的模型调用也没有用量观测，命中多少无从查看。

## 问题与证据（2026-12-06）

提供商的前缀缓存只命中两次请求从头开始相同的部分。查询分析一轮只发两条消息：system 是模板填入材料后的全文，user 是本轮输入（[Gateway 分析](../gateway/analysis.md)第 4.1 节）。模板的顺序是：

1. 开头一段说明：中文 90 字符，英文 257 字符；
2. 话题背景：路由到已有话题时，标题、摘要、最近一条进展记录与最近 3 轮，各截到 200 字符；
3. 会话最近几轮：最多 3 轮，用户消息与回复各截到 2000 字符；
4. 处理规则与输出格式：中文 806 字符，英文 1815 字符。

第 2、3 段每轮都变，所以第 4 段固定的规则虽然每轮相同，却排在变化的材料之后，命不中缓存。话题路由已经按缓存排布：system 只有固定说明，候选话题、会话轮次与本轮输入都写进 user 消息。

查询分析的能力事件 `gateway.analysis.capability.completed` 只带能力名、耗时与错误，不带 token 用量；话题路由的用量在 Gateway 终态事件中，查询分析没有对应的观测。

## 影响

- 只影响主动聊天：被动导入不运行查询分析，以默认值收口；入口判为闲聊的一轮也不运行它。
- 每次查询分析都按未命中缓存的价格为固定规则计费，延迟也随之增加；单次的量不大，随主动聊天的轮数累积。
- 没有用量观测，调整排布之后无法用数字对照前后的命中。

## 完成条件

- 两轮之间不变的说明排在每轮都变的材料之前，构成稳定的前缀；会话轮次仍作为参考材料写在 XML 块中，不作为对话消息发送（以用户与助手消息提供时，模型会接着对话回答用户，JSON 输出为空）；
- 查询分析的模型调用带上 token 用量，写法与话题路由的用量相同：输入 token 数、其中命中缓存的部分与总 token 数，能在事件中对照调整前后的命中；
- 提示词排布在提示词渲染的单元测试中覆盖；
- [Gateway 分析](../gateway/analysis.md)中查询分析的消息结构随之更新。
