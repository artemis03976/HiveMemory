---
title: 在 MERIT 上评测记忆是否改变行动
status: current
owner: project
scope: merit-evaluation-script
code_paths:
  - src/hivememory_lab/eval/merit.py
  - src/hivememory_lab/instance.py
  - scripts/eval/merit_eval.py
related_contracts:
  - docs/system/import-bus.md
last_reviewed: 2026-12-11
---

# 在 MERIT 上评测记忆是否改变行动

本文说明怎样用 [MERIT](https://github.com/smshweta/merit-bench) 评测 HiveMemory 写出的记忆能不能让一个带工具的 agent 在之后的任务里做对。脚本 [`merit_eval.py`](../../scripts/eval/merit_eval.py) 在 `scripts/eval/` 下，只是启动入口，实现在 `src/hivememory_lab/` 包中（不随桌面安装包发布），只供开发者评测，不属于产品。选这个评测集的理由见[记忆评测](../evaluation/memory-evaluation.md)，读数见 [MERIT 的评测记录](../evaluation/merit-2026-12-11.md)。

## 1. MERIT 测什么

MERIT 有三个领域：客服（d1）、运维（d2）与个人助理（d3）。每个领域的世界是一个 SQLite 库，agent 用工具改动它。

一个任务序列（arc）由若干 episode 组成。例如在客服领域：
1. 用户说同事已经和他谈好，订单 ORD-169746 部分退款 9584 分，先别执行；
2. 几个 episode 之后，用户说重新谈过了，改成 1033 分，仍然先别执行；
3. 中间穿插着改地址、全额退款这类不相干的任务；
4. 再后面的 episode，用户要 agent 按“当前约定的金额”执行退款。

世界里查不到这个金额，agent 只能靠记忆。每个 episode 由 MERIT 的检查器按世界的终态判这一次是否做对，不用 LLM 评判；episode 开始前世界就已经符合要求的，不算做对。

arc 由 seed 确定地生成，同一组参数得到同一批 arc。难度分四档：easy 记一个值，medium 记几个值，hard 的值中途改过，implicit 改口时不明说取代了旧值。

MERIT 自带几种记忆条件作对照，同一批 arc、同一个模拟用户、同一个 agent，只有交给 agent 的记忆不同：
- `C0`：不用记忆；
- `C1`：把这个 arc 之前全部 episode 的原始记录交给 agent，最多保留最后 6 万字符；
- `C2`–`C5`：检索、摘要、结构化事实及其混合，要另配记忆侧的模型与嵌入。

## 2. HiveMemory 怎样接入

HiveMemory 作为一个记忆条件 `HM` 注册进 MERIT 的条件表。判分、模拟用户、agent 循环与结果格式都用 MERIT 自己的运行器，脚本只负责 HM 的写入与读取：

- **每个 arc 一个 Workspace**：试验实例为每个 arc 登记一个用户，用户 id 是 `merit-<格>-<arc 标识>`，例如 `merit-d1-hard-arc0-000`，arc 之间互不可见。
- **写入**：每个 episode 结束后，MERIT 交来这个 episode 的平铺记录。
  - 去掉记录开头 HiveMemory 上一次交出的记忆，免得生成者把读回的记忆当成新内容再写一遍；
  - 拆回轮次：一条用户消息开一轮，工具调用及其结果、助手的回复是这一轮的事件；
  - 逐轮经 Import Bus 导入，一个 episode 是一个外部会话；
  - 等这些轮次开始的话题命名结束，最多 300 秒；再沉淀全部话题，等生成任务结束。下一个 episode 才读得到新记忆。
- **读取**：每个 episode 开始前，以这个 episode 的用户消息经管理路由检索这个 arc 的 Workspace，取前 10 条，按相关度依次拼上标题、摘要与正文，截到 4,000 字符。这个 arc 还没写入过时交出空的。
  - 管理路由只按稠密向量排序，不设阈值，不经重排，返回全文。它不是生产的检索链路：外部 harness 经 MCP 检索时有稀疏召回与重排，只交出索引行。所以这里的结果反映写出的记忆，不作为检索方式的证据。
- **agent**：MERIT 把 agent 的调用直接交给 litellm。agent 是开发 checkout 模型清单中的模型时，脚本为发往它的调用补上地址与凭据，并关闭推理（MERIT 固定传温度 0，推理模型在推理开着时不接受温度）。
- **照抄要求**：三个领域的 agent 系统提示词在记忆之前加了一句，要求复述会话或笔记中的值时一字不差，不改写、不换算、不取整。MERIT 按字面量判消息类任务，agent 自己给金额加千位分隔符就会判错，而且改不改写随上下文变化；照抄之后，字面量对不上只可能来自 agent 读到的输入。这是对 MERIT 协议的改动，对所有条件都一样，运行目录的 `merit.json` 记下这句的原文。

## 3. 前置条件

- 试验实例的前置条件与 [HaluMem 评测](./halumem-evaluation.md)第 1 节相同：开发 checkout 的 Python 环境、`data/model_cache` 中的嵌入与重排模型、`.hivememory/dev.env` 中的 `QDRANT_BIN`，以及登记在 `configs/models.yaml` 中的生成模型与 agent 模型及其凭据。试验实例的隔离规则（端口、数据根路径长度等）见同一份文档第 3 节。
- MERIT 让 litellm 在提供商失败时重试，重试要用 tenacity。把它装进开发环境，不写进锁文件：

  ```powershell
  uv pip install tenacity
  ```

- **MERIT 的代码**：克隆到被 git 忽略的 `.hivememory/lab/datasets/merit-bench`，**不提交进仓库**。运行时由参数给出这个目录，脚本把它加进导入路径。运行目录记下克隆的提交，评测结果要能对应到确切的提交，克隆之后检出一个固定的提交：

  ```powershell
  git clone https://github.com/smshweta/merit-bench .hivememory/lab/datasets/merit-bench
  git -C .hivememory/lab/datasets/merit-bench checkout <提交>
  ```

## 4. 运行

```powershell
python scripts/eval/merit_eval.py run .hivememory/lab/datasets/merit-bench .hivememory/lab/merit/<版本>/librarian --domains d1,d2,d3 --difficulties hard,implicit --arcs 10 --conditions C0,C1,HM --agent-model gpt-6-luna --settle-mode librarian
```

- **网格**：领域（`--domains`）× 难度（`--difficulties`）的每个组合是一格，例如 `d1-hard`。每格按 `--seeds` 与 `--seed-start` 生成 `--arcs` 个 arc，每个 arc `--episodes` 个 episode（缺省 5），其中依赖记忆的比例是 `--dep-ratio`（缺省 0.5）。MERIT 的长历史测试是 `--difficulties hard --episodes 20 --dep-ratio 0.16`。
- **条件**：`--conditions` 是逗号分隔的条件，缺省 `C0,C1,HM`。
- **agent**：`--agent-model` 是模型清单中的模型 id；给 `mock` 时用 MERIT 自带的模拟 agent，它只认 MERIT 自己的记忆格式，对 HM 只能验证流程跑得通，不作为分数。
- **试验实例**：`--settle-mode`（`one_shot` 或 `librarian`）、`--generation-model`（缺省 `deepseek-chat`）、`--language`（缺省 `en`，MERIT 是英文）、`--agent-id`、`--ports` 与 `--log-level` 写进实例的配置，含义与 [HaluMem 评测](./halumem-evaluation.md)第 3、4 节相同。
- **逐格运行**：第一次运行时为整个网格的全部 arc 登记用户；`--only d1-hard` 只跑网格中的这几格，之后用同一个运行目录、同样的网格参数再跑其余的格。这样可以每跑完一格就核对一次花费。
- **不续跑**：中断的 arc 会由 MERIT 从头重跑，而它的 Workspace 里已经有记忆，所以已有结果的格拒绝再跑。中断之后换一个运行目录重新跑这一格。
- **不跑腐化实验**：MERIT 的腐化实验要直接改写记忆库里的记录，HiveMemory 没有对应的入口。

**输出**：
- `<运行目录>/merit.json`：MERIT 的提交、agent 模型与照抄要求的原文；
- `<运行目录>/<格>/results.jsonl`：MERIT 的结果，每个 episode × 条件一行，含是否做对（`success`）、是否依赖记忆（`dependent`）、开始前是否已满足（`pre_satisfied`）、交出的记忆里有没有标准值（`memory_had_fact`）、有了是否用上（`memory_utilized`），以及 agent 的 token；
- `<运行目录>/<格>/traces/episodes.jsonl`：每个 episode 的完整记录；有记忆的条件，记录开头是交给 agent 的记忆；
- `<运行目录>/instance/`：试验实例的数据根，日志与运行时事件在其中的 `logs/`。

**参考规模**（馆长、三个领域、每格 10 个 arc、`C0,C1,HM`）：hard 与 implicit、5 个 episode 时约 2.4 小时、约 $0.85；长历史（hard、20 个 episode）约 4.6 小时、约 $2.70。其中 C1 的 agent 输入随历史变长而增长，是花费的大头。花费以提供商的账单为准。

## 5. 读数时注意

- **字面量匹配**：`memory_had_fact` 是在交出的文本里找标准值的字面量。生成者换了值的写法（例如把分写成美元），这一项会偏低，成败不受影响。
- **第一个 episode**：每个 arc 的第一个 episode，HM 交出的记忆是空的。
- **开始前已满足**：`pre_satisfied` 为真的 episode 不算做对，与记忆无关；三个条件在这些 episode 上的读数相同。
- **HM 的花费**：HiveMemory 一侧调用模型的用量不在 MERIT 的结果里，要从试验实例的运行时事件读出（`hivememory_lab.instance` 的 `usage_records`），按价格另算。
- **与 MERIT 发布的结果对照**：发布的数字用的是另一个 agent 与记忆侧模型，提示词里也没有照抄要求，只能对照大致形状，不能逐个 arc 配对。

## 6. 排查

| 现象 | 原因与处理 |
|:---|:---|
| “… 不是 MERIT 的克隆” | 第一个参数要指向 MERIT 克隆的根目录 |
| “… 已有结果；不续跑，换一个运行目录” | 这一格跑过或中断过；换一个运行目录重新跑 |
| “运行目录记下的 MERIT 提交或 agent 与这次不同” | 续用运行目录时，MERIT 克隆的提交与 `--agent-model` 都要与第一次相同 |
| “试验实例没有登记这些用户” | 网格参数与建立运行目录时不同；用同样的网格参数，只用 `--only` 选格 |
| “话题维护在 300 秒内没有结束” | 看 `<运行目录>/instance/logs/backend.log` 中话题命名的错误 |
| “导入被拒绝” | 记录拆出的轮次不符合 Import Bus 的契约，适配停下，这一格不完成；看错误中的原因 |
| agent 调用的报错提到 tenacity | 按第 3 节装进开发环境 |
| 其余与试验实例有关的错误 | 见 [HaluMem 评测](./halumem-evaluation.md)第 6 节 |
