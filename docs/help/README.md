---
title: HiveMemory Help
status: current
owner: project
scope: user-and-operator-guides
code_paths:
  - pyproject.toml
  - frontend/package.json
  - frontend/vite.config.ts
  - docker/
  - configs/
  - src/hivememory/server/
  - integrations/hivememory/
  - integrations/hivememory/node/dsh/
  - scripts/
related_contracts:
  - docs/contracts/routes-and-events.md
last_reviewed: 2026-12-16
---

# HiveMemory Help

本目录面向需要安装、运行、配置和排查 HiveMemory 的开发者与个人部署者。Help 回答“如何安全完成一项操作”，当前设计为什么这样划分则由 [Project](../PROJECT.md)、[System](../system/README.md)和各子系统文档维护。

## 当前指南

- [使用桌面客户端](./desktop-client.md)：Windows 安装版的安装、首次启动、升级、删除记忆数据与卸载；
- [安装与启动](./setup.md)：Docker 一体化运行、本地开发、端口、health/readiness、验证，记忆系统重设计开发线上的版本有哪些能力调用时报错、怎样与日常实例隔离，以及外部 harness 的接入入口；
- [接入 Claude Code](./claude-code-plugin.md)：Claude Code 插件的安装、凭据、配置、确认、排查与更新；
- [接入 DeepSeek Harness](./deepseek-harness-plugin.md)：dsh 插件的安装（Windows 桌面端与命令行）、凭据、配置、确认、排查与更新；
- [接入 Codex](./codex-plugin.md)：Codex 插件（与 Claude Code 合用插件目录）在 Windows 上的安装、hook 信任、凭据、配置、确认、排查与更新；
- [接入 pi](./pi-plugin.md)：pi 扩展（同一插件目录中的 pi 包）在 Windows 上的安装、凭据、配置、确认、排查与更新；
- [配置指南](./configuration.md)：配置来源、Provider 凭证、Model Registry、环境变量和生效边界；
- [故障排查](./troubleshooting.md)：Qdrant、模型预热、LLM、前端连接、mock 数据、日志与 Settings 常见问题；
- [在 HaluMem 上评测记忆生成](./halumem-evaluation.md)：开发者用的隔离试验实例，HaluMem 对话的导入、按官方协议判分与报告；
- [把历史会话记录导入试验实例的话题](./history-import.md)：开发者用，把本机 Claude Code 与 Codex 的历史会话记录按发生的先后导入试验实例，逐轮查看话题的落点与增长；
- [回查话题时间线](./topic-timeline-replay.md)：开发者用，在隔离目录中按给定归属回放已经封口的交互，重启或重建索引之后按原范围读回；
- [提示词小评测集：对照几组生成提示词](./prompt-evaluation.md)：开发者用，在两份冻结的小切片上同时运行几组代码、每组几次，判定写出的记忆并按组汇总；
- [在 MERIT 上评测记忆是否改变行动](./merit-evaluation.md)：开发者用，HiveMemory 作为 MERIT 的一个记忆条件，按世界的终态判 agent 用了记忆之后有没有做对。

## 选择运行方式

| 目标 | 建议入口 | 浏览器地址 |
|:---|:---|:---|
| 快速体验完整 Web UI | Docker Compose，应用与 Qdrant 一起启动 | `http://localhost:8000` |
| 修改后端或前端 | 本地 Python 服务 + Vite，Qdrant 可由 Docker 单独运行 | `http://127.0.0.1:5173` |
| 只验证 HTTP API | 本地 `hivememory-server` | `http://localhost:8769` |

开发端口与 Docker 端口属于两种启动形态，不是冲突配置。任何排障都应先确认自己运行的是哪一种。

旧入口已经移入 [`archive/legacy-docs/SETUP.md`](../archive/legacy-docs/SETUP.md)，只用于追溯历史启动方式；所有当前操作以本目录为准。
