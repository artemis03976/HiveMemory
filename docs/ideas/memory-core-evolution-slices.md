---
title: 记忆核心：v0.8.2 之后的候选演进切片
status: idea
horizon: candidate
owner: patchouli
scope: memory-core-post-v082-candidate-evolution-slices-and-validation-gates
related_current:
  - docs/ROADMAP.md
  - docs/architecture/short-term-memory.md
  - docs/patchouli/generation.md
  - docs/patchouli/memory-library.md
related_docs:
  - docs/ideas/memory-three-tier-architecture.md
  - docs/plans/sqlite-memory-record-store.md
  - docs/plans/memory-flow-write-path.md
  - docs/plans/memory-library-shape-and-index.md
  - docs/evaluation/memory-evaluation.md
  - docs/evaluation/halumem-2026-12-09.md
  - docs/evaluation/merit-2026-12-11.md
  - docs/plans/topic-opened-by-explicit-request.md
  - docs/ideas/memory-confidence.md
  - docs/ideas/memory-type-system.md
  - docs/ideas/PatchouliPageFoldingRawEvidenceDesign.md
  - docs/ideas/lightweight-footprint.md
  - docs/ideas/experiment-field.md
  - docs/governance/baselines/librarian-cost-and-model-usage-observation-2026-12-09.md
  - docs/todo/perception-familiar-split-by-mechanism.md
  - docs/todo/query-understanding-prefix-cache.md
  - docs/todo/update-base-version-and-base-changed-hint.md
last_reviewed: 2026-12-11
---

# 记忆核心：v0.8.2 之后的候选演进切片

## 0. 文档性质

本文承接 [三层架构、同构代谢与工作态驱动](./memory-three-tier-architecture.md) 与 `v0.8.2` 之后的现状，把记忆核心后续的演进拆分为若干低风险、可独立验证的候选切片，写明各切片解决的问题、前置依赖、验证方式与升级为 [Plans](../plans/README.md) 的条件。

本文不是实施计划，也不构成版本排期或顺序承诺；具体决定实施哪一切片时，按 [Plans 规则](../plans/README.md) 拆出或推进对应的单 PR 计划。

## 1. 拆分原则

- **先拿基线再改架构**：在改动写入主线或新建大型索引之前，先补齐已有新机制（馆长与编辑集）的评测与日常花费数据，避免被旧机制（已冻结的 `one_shot`）遗留的症状误导判断。
- **先立真相底座，再长上层结构**：把事务型记录系统与热检索索引分开，解除归档层尴尬与并发/原子性瓶颈，再在其上生长经历节点、关联边与主题目录。
- **先打通日常主力闭环，再向远期能力延伸**：优先让 plugin 模式（外部 harness 经 MCP + Import Bus）在真实日常使用中获得可验证的改善；中期 → 长期的自动凝结与 controller 模式的主动式运行时延伸明确后置，等待真实中期结构与反馈信号跑稳。
- **每片可单独检验**：每个切片都对应一个具体缺口与可观察结果，不把多个未验证的假设绑在一次大重构里。

## 2. 候选演进切片总览

```text
切片 0（基线摸底：馆长复测与日常花费）
  │
  ├──────────────────────────────┐
  ▼                              ▼
切片 1（记录系统底座 + 冷热状态化）  切片 3（馆长转正与写入主线收口）
  │                              │
  ├──▶ 切片 2（退役话题留为经历节点）
  │         │
  ├──▶ 切片 4（最小反馈闭环与质量信号）◄──┘
  │         │
  └─────────┴──▶ 切片 5（轻量主题索引与工作态驱动读侧闭环）
                      │
                      ▼
                 切片 6（远期：中期 → 长期同构沉淀与主动式运行时延伸）
```

| 切片 | 核心目标 | 主要依赖 | 对应的计划 / 阻塞 |
| :--- | :--- | :--- | :--- |
| 切片 0 | 补齐馆长（编辑集版）的 HaluMem 复测、MERIT 评测与日常花费基线（已完成） | 无（仅基于现状运行） | [HaluMem 复测](../evaluation/halumem-2026-12-09.md)、[MERIT 评测](../evaluation/merit-2026-12-11.md)、[馆长花费基线](../governance/baselines/librarian-cost-and-model-usage-observation-2026-12-09.md) |
| 切片 1 | 引入 SQLite 记录系统底座，Qdrant 退化为可重建热索引，冷热归档状态化（已成型为 Plan） | 无 | [SQLite 记录系统底座与派生热索引](../plans/sqlite-memory-record-store.md)（`storage-form` 已关闭） |
| 切片 2 | 退役话题留存为经历节点并与记忆挂钩，接通短 → 中时间轴 | 切片 1 | [中期库计划](../plans/memory-library-shape-and-index.md) 时空图索引第一步 |
| 切片 3 | 补齐馆长生产缺口并评估替代 `one_shot`，对齐主动写入与被动结算 | 切片 0（切片 1 可提供原子提交） | 解开 [写入链路计划](../plans/memory-flow-write-path.md) 的 `path-meet` |
| 切片 4 | 补齐置信度、修订原因、删除记录、长期指令与取代边消费，建立反馈信号 | 切片 1、3 | [置信度 Idea](./memory-confidence.md)、[中期库计划](../plans/memory-library-shape-and-index.md) |
| 切片 5 | 建立轻量主题目录、常驻入口与按焦点激活的读侧闭环，接通潜意识唤醒 | 切片 1、2、4 | [中期库计划](../plans/memory-library-shape-and-index.md) 读的一侧与图索引 |
| 切片 6 | 按主题簇落地中期 → 长期同构沉淀；将工作态驱动延伸至 controller / Alice | 切片 4、5 及长程数据 | [三层架构 Idea](./memory-three-tier-architecture.md) |

---

### 切片 0：馆长写入主线的基线摸底（已完成）

- **解决什么问题**：当前默认沉淀仍是已冻结的 `one_shot`，许多登记的痛点（被动提取膨胀、dense top-1 误合并、折叠复杂度）都来自旧机制；而新机制“馆长 + 编辑集修订”合入后，需要补齐 HaluMem 复测、真实使用行为评测与日常花费基线。
- **已完成产出**：
  - 编辑集版馆长的 HaluMem 复测（[2026-12-09 报告](../evaluation/halumem-2026-12-09.md)）；
  - 接入 MERIT 观察 agent 在低难度任务中主动使用记忆的行为基线（[2026-12-11 报告](../evaluation/merit-2026-12-11.md)）；
  - 日常实例馆长步数、前缀缓存命中与费用统计（[馆长花费基线](../governance/baselines/librarian-cost-and-model-usage-observation-2026-12-09.md)）。
- **结论作用**：证实馆长与提示词收敛在低难度与基准抽取上已有稳定基线，下一步瓶颈转向存储与检索解耦（切片 1）及馆长生产缺口收口（切片 3）。

### 切片 1：事务型记录系统底座与冷热状态化（已升级为成型 Plan）

- **升级去向**：`storage-form` 已关闭（存储与索引彻底分离：SQLite 记录系统为真相，Qdrant 退化为可随时重建的派生热检索索引），本切片的单 PR 详细设计、迁移方案与验收标准已升级为 [SQLite 记录系统底座与派生热索引](../plans/sqlite-memory-record-store.md)。
- **留待后续切片的部分**：断定边（`supersedes` / `contradicts`）表留待切片 4 有真实生产读写方时按增量迁移添加；馆长整次结算多条记忆的整批原子提交留待切片 3，切片 1 先落地单事务原子合并与最小 `deleted_memories` 表。

### 切片 2：退役话题保留为经历节点，接通短 → 中时间轴

- **解决什么问题**：v0.8.1–v0.8.2 建成的路由、命名与进展记录在话题池满退役时即被删除，短 → 中时间轴在此断开，去掉 `WORK_IN_PROGRESS` 后“留在时间轴上”也缺少承接物；同时每次沉淀重复冻结话题全部交互为互相重叠的 `InteractionArtifact`。
- **范围（候选）**：
  - 话题离开活跃池（池满或手动退役）后不再删除日志，转为记录系统中的**经历节点**（保留标题、摘要、时间范围、进展记录与原文引用），并与本话题产出的记忆建立多对多关联；
  - 评估沉淀来源记录复用话题原始记录的稳定引用，减少重叠快照（衔接 [全链路原始资料保存](./PatchouliPageFoldingRawEvidenceDesign.md)）。
- **为什么优先**：时空图索引中确定性最高、零额外模型调用的第一步，不依赖 LLM 建主题树即可单独验收。
- **升级为 Plan 的条件**：切片 1 记录系统就位；明确经历节点的保留策略、容量与用户删除级联规则。

### 切片 3：馆长转正与写入主线收口

- **解决什么问题**：消除新旧两套写入主线长期并行带来的心智与维护负担，收敛主动写入（Mode B）与被动结算的职责分工。
- **范围（候选）**：
  - 补齐馆长已知缺口（单 Workspace 并发馆长串行锁、可见性隔离策略、按需读取已有记忆的引用段）；
  - 若切片 0 基线通过，推动馆长成为默认沉淀方式，并明确 `one_shot` 与折叠机制的退场或保留边界；
  - 重新收口 [写入链路计划](../plans/memory-flow-write-path.md) 的 `path-meet`：在馆长作为终态收尾者的前提下，确定主动写入的背景来源（同步点 vs 保持轻量 + 来源链接）以及是否退出脆弱的 dense top-1 查重合并。
- **升级为 Plan 的条件**：切片 0 给出清晰的质量与花费结论；owner 就 `path-meet` 及 `one_shot` 去留作出决定。

### 切片 4：最小反馈闭环与质量信号落地

- **解决什么问题**：当前系统缺少真实的质量下行与上行信号——`confidence` 92% 塌缩在 0.9 以上且任何修订均重置为 1.0，`verification_status` 无写入方，plugin 模式无负反馈，用户手动删除不留痕迹，导致“全自主维护”缺少校准依据。
- **范围（候选）**：
  - 落地 [置信度 Idea](./memory-confidence.md) 的最小路径：修订不再一律重置为 1.0；按系统可知来源给出起始值；馆长 `revise_memory` 区分“当初记错了”与“后来情况变了”；
  - 馆长读取删除记录与长期指令，避免重复提取用户已明确删掉的噪声类型；
  - 检索与读取消费 `supersedes` 断定边：被取代的记忆在检索中降权，读取时提示已被哪条取代；
  - 探索将 `search → read` 的隐式采纳信号与资源记忆机械检查（路径/符号/版本锚核对）接入 `verification_status`。
- **升级为 Plan 的条件**：切片 1 提供断定边与删除记录存储；明确存量记忆置信度与 `min_confidence` 过滤的兼容方案。

### 切片 5：轻量主题索引与“工作态驱动”读侧闭环

- **解决什么问题**：[中期库计划](../plans/memory-library-shape-and-index.md) 中“读的一侧”仍处于搁置；plugin 模式日常会话开始时没有任何常驻入口或稳定偏好送达；检索仍是平铺 ANN 搜词，未利用当前话题焦点与跨层关系；休眠记忆没有唤醒机制。
- **范围（候选）**：
  - 在经历节点之上引入由馆长维护的轻量**主题目录节点**（默认倾向薄导航目录，指向相关原子与当前主状态，不重写厚 wiki），以及会话入口用的极小**常驻索引**（含稳定用户偏好/长期原则的占位）；
  - 建立“工作态驱动”的最小向下链路：按当前话题焦点与关联结构点亮相关约束、旧决定与踩坑，并在读取时呈现带认识论与演化状态标注的统一阅览视图；
  - 建立休眠档案的**潜意识唤醒**最小机制（如精确实体/关键词命中或热库稀疏时的低成本回查与按需激活）；
  - 顺带补齐检索侧已有缺口（如 Gateway `keywords` 进入独立 sparse 查询）。
- **升级为 Plan 的条件**：切片 1、2 就位；确定主题目录与记忆原子的粒度分工及 plugin 模式送达方式；在 [试验场](./experiment-field.md) 建立“找 / 用”插座的对照基线（结合[记忆评测](../evaluation/memory-evaluation.md)），确保新机制在真实任务与隐式正例上不交“记忆税”。

### 切片 6（远期）：中期 → 长期同构沉淀与主动式运行时延伸

- **解决什么问题**：真正落地 [三层架构 Idea](./memory-three-tier-architecture.md) 中的长期记忆层，并验证 [VISION](../VISION.md) 中 memory-native 原生运行时的结构性优势。
- **范围（候选）**：
  - 落地按主题簇的**中期 → 长期同构沉淀**（变冷阶段收官复盘 + 跨语境高频提前固化），产出跨周期原则、心智模型与可复用 Pattern，并保留指向中期记忆与短期原文的完整溯源链；
  - 将“长期先验 + 短期焦点激活中期工作集 + 演化/冲突信号”接入 controller 模式与 Alice 原生运行时，验证上下文编译、任务恢复与记忆状态变化驱动的主动唤醒。
- **为什么后置**：依赖中期主题簇结构、真实反馈信号与较长周期的使用数据积累；过早实施容易脱离真实样本，引入难以验证的抽象复杂度。

## 3. 可穿插处理、不抢主线的独立事项

以下事项边界清晰、范围收敛，可在主线间隙按需穿插，不阻塞上述切片：

- [话题路由：新话题只由明确的请求开启](../plans/topic-opened-by-explicit-request.md)（消除派生会话与无请求无话题边界）；
- [PerceptionFamiliar 按机制拆分](../todo/perception-familiar-split-by-mechanism.md)；
- [查询分析的提示词命中前缀缓存](../todo/query-understanding-prefix-cache.md)；
- [UPDATE 登记的基础版本与“基础已变”的提示](../todo/update-base-version-and-base-changed-hint.md)。

## 4. 可能改变切片顺序的实测条件

- 若切片 0 显示馆长在编辑集后的更新幻觉率仍高、或日常花费难以接受，应先针对瓶颈调整（例如优先补轻量索引帮馆长找准旧记忆，或优化馆长对话页预算），暂缓切片 3 转正。
- 若切片 4 与常驻偏好入口落地后，日常使用与工作流评测显示大部分痛点已由“馆长 + 经历节点 + 反馈信号”解决，则切片 5 的主题目录应进一步收薄，避免为建图而建图。
- 若 [轻量化 Idea](./lightweight-footprint.md) 中的检索评测表明嵌入式存储配合 FTS5 与轻量向量足以支撑个人规模，切片 1 的记录系统可顺势评估是否进一步简化本地向量引擎依赖。
