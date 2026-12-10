---
title: 提示词小评测集：对照几组生成提示词
status: current
owner: project
scope: prompt-evaluation-script
code_paths:
  - src/hivememory_lab/eval/prompt_eval.py
  - src/hivememory_lab/eval/halumem.py
  - src/hivememory_lab/eval/history_import.py
  - src/hivememory_lab/instance.py
  - src/hivememory_lab/replay/mid_term.py
last_reviewed: 2026-12-10
---

# 提示词小评测集：对照几组生成提示词

本文说明怎样用 [`prompt_eval.py`](../../scripts/eval/prompt_eval.py) 比较几版记忆生成的提示词：同一份冻结的数据，几组代码各跑几次，判定写出的记忆，按组汇总。脚本只是启动入口，实现在 `src/hivememory_lab/` 包中，只供开发者评测，不属于产品。

## 1. 要解决的问题

改了生成提示词，要知道写出的记忆变好了还是变坏了。完整的 [HaluMem 评测](./halumem-evaluation.md)要跑几个小时，而且只有英文的对话；日常用的提示词是中文，材料主要是编码会话。生成模型的采样也不固定：同一份材料跑两次，写出的记忆就不一样，只跑一次分不清差别来自提示词还是来自运气。

小评测集因此做三件事：

- 用两份小切片，各测一种语言与一种材料；
- 每组代码跑几次（seed），几次之间的差别就是稳定性；
- 几组、几次同时运行，一次对照在一小时左右跑完，花费几美元。

## 2. 一个例子

比较“共享原则”的提示词改动时（2026-12-10），对照组是 master 的提交，候选组是改了提示词的提交：

1. 用 `prepare` 在两个提交上各建一个 worktree 与 venv；
2. 用 `init` 定义两份切片：HaluMem 用户 15、19、6 的前 20 次会话（英文），以及会话记录快照中 2026-10-24 的 50 轮（中文）；结算方式为馆长，每组 3 个 seed；
3. 用 `run` 同时启动 12 次运行（2 组 × 3 个 seed × 2 份切片），同时 6 个实例，约 35 分钟跑完；
4. 用 `judge` 判定，`compare` 写出汇总：每项读数是 3 个 seed 的均值与最小、最大值，以及候选组减对照组的差。

生成、话题维护与路由约 $3，判定约 $3。

## 3. 基本概念

- **组**：一个 worktree，它的 venv 中的 hivememory 来自这个 worktree 的 `src`。试验实例的后端由驱动所在的 Python 启动，脚本用这一组的 venv 运行驱动，后端于是跑这一组的代码；驱动（入口与它在 `hivememory_lab` 中的实现）、个人配置、模型缓存与判定都来自运行 `prompt_eval.py` 的开发 checkout，几组共用同一套。为此驱动进程的 `PYTHONPATH` 以这个 checkout 的 `src` 开头；试验实例的后端不继承 `PYTHONPATH`，仍从这一组的 venv 导入这一组的代码。
- **运行**：一组的一个 seed 在一份切片上跑一次，有自己的试验实例（[在 HaluMem 上评测记忆生成](./halumem-evaluation.md)第 3 节）、端口与运行目录。生成队列每个实例同时只执行两个任务，所以几个 seed 分在不同的实例上并行，不放进同一个实例。
- **对话切片**（`dialogue`）：HaluMem 中几个用户的前几次会话，英文，由 `halumem_eval.py run` 驱动；有标准答案。
- **工作流切片**（`workflow`）：冻结的 Claude Code 与 Codex 会话记录中的一段时间窗口，中文，由 `import_history.py run --generate` 导入，窗口末尾沉淀剩下的话题（[把历史会话记录导入试验实例的话题](./history-import.md)第 6 节）；没有标准答案。
- **评测目录**：一次评测的全部内容所在的目录。lab 中按主题与版本组织，一次评测就是一个版本目录，例如 `.hivememory/lab/generation-prompt/v1-shared-principles`。
- **判官**：判定用的模型，不能与生成模型相同。

## 4. 前置条件

- 与 HaluMem 评测相同的开发环境：Python 环境、`data/model_cache` 中的嵌入与重排模型、`.hivememory/dev.env` 中的 `QDRANT_BIN`（[在 HaluMem 上评测记忆生成](./halumem-evaluation.md)第 1 节）；另外要有 `uv`。
- 对话切片的数据：`HaluMem-Medium.jsonl` 与官方的评判提示词目录（同上第 2 节）。
- 工作流切片的数据：一份冻结的会话记录快照，目录下有 `claude-code` 与 `codex` 两个子目录。
- 生成模型与判官登记在开发 checkout 的 `configs/models.yaml`，凭证照常配置。
- 一份价格文件（第 8 节），用来换算花费与设停止线。
- 内存：一个试验实例约 3.3 GB（后端约 3.2 GB，Qdrant 约 0.1 GB），同时运行的实例数按空闲内存定。

## 5. 准备各组

```powershell
python scripts/eval/prompt_eval.py prepare D:/Projects/HiveMemory-eval/control <对照组的提交>
python scripts/eval/prompt_eval.py prepare D:/Projects/HiveMemory-eval/candidate <候选组的提交>
```

`prepare` 在给定的提交上建一个 detached worktree，并在其中 `uv sync --frozen` 建立 venv。要比较的改动先提交：`run` 拒绝 `src` 有未提交改动的组。

## 6. 定义一次评测

```powershell
python scripts/eval/prompt_eval.py init .hivememory/lab/<主题>/<版本> --halumem .hivememory/lab/datasets/halumem/HaluMem-Medium.jsonl --users 15,19,6 --sessions 20 --transcripts <快照目录> --since 2026-10-24T00:00:00-05:00 --until 2026-10-25T00:00:00-05:00 --settle-mode librarian --seeds 3
```

- `--slices` 选切片，`dialogue`、`workflow` 逗号分隔，缺省两份都要；选了的切片要给出它的数据参数，工作流切片的窗口内没有轮次时拒绝。
- `--sessions` 是每个用户的前几次会话（驱动跳过的问答会话不算）；窗口的两端要写明时区。
- `--settle-mode` 缺省 `librarian`，`--generation-model` 缺省取主配置，`--seeds` 缺省 3。
- 定义写进评测目录的 `eval.json`，连同数据集与快照清单的哈希，之后不再改变；评测目录已经有定义时拒绝。`run` 每次先核对数据与定义时相同。

先试通再跑全部：在 lab 之外的临时目录用同样的命令定义一个小评测（例如 `--sessions 2`、`--seeds 1`、更短的窗口），确认链路走通、判定合格之后删除它，正式的评测目录才放进 lab。

## 7. 运行

```powershell
python scripts/eval/prompt_eval.py run <评测目录> --group control=D:/Projects/HiveMemory-eval/control --group candidate=D:/Projects/HiveMemory-eval/candidate --instances 6
```

- 每组先核对：venv 中的 hivememory 来自这个 worktree 的 `src`，`src` 没有未提交的改动。核对通过后记下提交与提示词文件（`src/hivememory/i18n/prompts.py`）的哈希；之后再运行时组的提交或哈希变了，就拒绝。
- 运行按 seed、切片、组交错排队，几组在同一批里同时运行，提供商一侧的时段与延迟对各组相同。`--instances` 是同时运行的实例数（缺省 6），`--max-minutes` 是每次运行的时限（缺省 120），超时的运行连同它的后端与 Qdrant 一起结束。
- 端口按运行的序号从 18800 起分配（Qdrant 从 19800 起，每次两个），避开日常实例与开发实例。
- 一次运行完成的条件：驱动正常退出；对话切片没有失败的会话；工作流切片写出了最终的库。工作流切片完成时另把实例的 Artifact 导出到运行目录的 `export/`（[`replay/mid_term.py export`](../../scripts/replay/mid_term.py)：每条记忆的各版与它们所指的交互快照），供忠实的判定取依据。完成的运行写下 `prompt_eval.done.json`。
- 可以续跑：已经完成的运行跳过，之后加入的组照样运行。对照组的运行在代码与切片不变时复用，改了候选组只需加一组再跑。

## 8. 判定

```powershell
python scripts/eval/prompt_eval.py judge <评测目录> --judge-model gpt-6-luna --prices <价格文件> --stop-dollars 5 --halumem-prompts .hivememory/lab/datasets/halumem/prompts
```

判定有两类：

- **忠实**（两份切片）：最终的库中每条记忆拆成原子事实，对照依据标为成立、过时、没有依据或矛盾；没有依据的再标一类：只有助手说过却记成用户的、生成者自己加的（关联、解释、排序、强调、概括或评价）、写给以后的助手的建议或用法、其他。依据在对话切片是这个用户在切片内的全部对话，在工作流切片是建成与修订这条记忆的那几次沉淀的交互快照。按运行与记忆的哈希抽约 10% 再判一次，报告两次之差。
- **覆盖与更新**（只有对话切片）：HaluMem 专属的判定，`judge` 在忠实之后对每次对话运行调用 `halumem_eval.py judge --kinds library,update`（[在 HaluMem 上评测记忆生成](./halumem-evaluation.md)第 5 节）。覆盖是每次会话的要点对照这次会话结束时的库；更新是官方的检索判法，要 `--halumem-prompts` 给出的官方提示词。

忠实的每次调用是一条系统消息与一条用户消息，用户消息的第一段是依据，末尾带显式缓存断点：同一份依据的第一次调用写入缓存，其余命中它。输出不合格时把输出与错误说明追加进对话再问一次，仍不合格的记为无效判定。碰到速率上限时依次等待几秒到一分钟再试。`judge` 可以续跑，已判过的调用跳过。

`--stop-dollars` 只管忠实的判定：累计花费（含此前各次 `judge`）超过停止线之后不再发新的调用，需要价格文件。覆盖与更新的判定没有停止线，调用数与花费都小，见 `halumem_eval.py` 自己的输出。

**价格文件**是一个 JSON 对象，键是模型标识（用量中出现的写法，例如 `deepseek/deepseek-flash`；路由的用量不带模型标识，记为 `gateway`），值是每百万 token 的价格：`input`、`cached`、`output`，可选 `cache_write`；按时段计价的另给 `off_peak`：`factor`（非高峰的倍数）、`peak_hours_utc`（高峰的整点，UTC）与 `weekdays_only`。价格会变，不写进代码；精确的花费以提供商的账单为准。

## 9. 汇总

```powershell
python scripts/eval/prompt_eval.py compare <评测目录> --baseline control --prices <价格文件>
```

`compare` 在评测目录写出 `report.md` 与 `metrics.json`，两份切片分开：

- 每项读数是几个 seed 的均值与最小、最大值，以及各组减基准组的差；
- 库：记忆条数、平均正文字数、原子事实数，馆长的沉淀次数、步数与修订条数；
- 忠实：四种标签与没有依据的四类，各占原子事实的比例；
- 对话切片另有：要点在会话结束时记下了、只有旧说法与没有记下的比例，按重要度加权的召回，更新要点记下新说法的比例，官方更新判法的四种结果，干扰要点被记下的比例，以及逐用户的方向（几个 seed 的均值相比，几个用户上候选组更高）；
- 路由的三种结局各几次（调用并拿到回复、超时或出错后兜底、没有调用），生成、话题维护与路由的 token 与花费，忠实评判的花费（都按价格文件与调用时刻的时段换算），无效判定数与复判之差。

汇总只报读数，不给结论。

## 10. 评测目录

| 文件 | 内容 |
|:---|:---|
| `eval.json` | 定义：切片、结算方式、生成模型、seed 数，各组钉住的提交与提示词哈希，各次运行的端口 |
| `runs/<组>-<seed>-d\|w/` | 一次运行的目录与试验实例；对话运行另有 `judged.jsonl`（覆盖与更新的判定），工作流运行另有 `library.jsonl` 与 `export/` |
| `runs/<运行>.log` | 驱动的输出 |
| `judged/<运行>.jsonl` | 忠实的判定，每次调用一行 |
| `report.md`、`metrics.json` | 汇总 |

## 11. 排查

| 现象 | 原因与处理 |
|:---|:---|
| “没有 venv，先运行 prepare” | 这个 worktree 不是 `prepare` 建的，或 `uv sync` 失败了；重新 `prepare` |
| “venv 中的 hivememory 来自 …” | venv 装的是别处的 hivememory；在这个 worktree 中重新 `uv sync --frozen` |
| “src 有未提交的改动” | 先提交要比较的改动，再用新的提交 `prepare` 一组 |
| “组 … 与第一次运行时不同” | 同一个名字的组换了提交；换一个组名，或换一个评测目录 |
| “… 没有完成：有失败的会话 / 没有写出最终的库” | 看 `runs/<运行>.log` 与运行目录下 `instance/logs/backend.log`；修好之后再 `run`，完成的运行跳过 |
| “判官不能与生成模型相同” | 换一个判官 |
| “价格文件中没有判官 … 的价格” | 停止线要按判官的价格换算；在价格文件中补上 |
| 端口、数据根路径、模型缓存与 Qdrant 的问题 | 同 [在 HaluMem 上评测记忆生成](./halumem-evaluation.md)第 6 节 |

## 12. 参考

| 概念 | 位置 |
|:---|:---|
| 评测的五个子命令 | [`hivememory_lab/eval/prompt_eval.py`](../../src/hivememory_lab/eval/prompt_eval.py) |
| 对话切片的驱动与覆盖、更新的判定 | [`hivememory_lab/eval/halumem.py`](../../src/hivememory_lab/eval/halumem.py) |
| 工作流切片的导入 | [`hivememory_lab/eval/history_import.py`](../../src/hivememory_lab/eval/history_import.py) |
| 试验实例与按模型分出的用量（`usage_records`） | [`hivememory_lab/instance.py`](../../src/hivememory_lab/instance.py) |
| Artifact 的导出 | [`hivememory_lab/replay/mid_term.py`](../../src/hivememory_lab/replay/mid_term.py) |
