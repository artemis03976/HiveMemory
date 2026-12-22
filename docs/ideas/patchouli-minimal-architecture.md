---
title: Patchouli 的最小架构与组件职责
status: idea
horizon: candidate
owner: patchouli
scope: patchouli-minimal-architecture
code_paths:
  - src/hivememory/patchouli/system.py
  - src/hivememory/patchouli/runtime/
  - src/hivememory/patchouli/services/
  - src/hivememory/patchouli/topics/
  - src/hivememory/patchouli/short_term/
  - src/hivememory/memory_library/library.py
  - src/hivememory/memory_library/topics/
  - src/hivememory/memory_library/short_term/
related_current:
  - docs/architecture/boundaries.md
  - docs/patchouli/README.md
  - docs/patchouli/memory-library.md
related_ideas:
  - docs/ideas/topic-system.md
  - docs/ideas/short-term-memory-and-context-compaction.md
  - docs/ideas/memory-write-side.md
last_reviewed: 2026-12-22
---

# Patchouli 的最小架构与组件职责

## 1. 从一轮还没写完的交互说起

一轮交互已经确认归入话题 A。等到 Agent 交回结果时，其他会话的工作已经把 A 挤出了话题池。此时仍要把这一轮写进 A，写回本身不让 A 重新入池。提交方等不到结果，用同一标识重发，也只能得到一次追加。

换一种情况，外部会话直到交回结果时才让系统第一次看到这轮交互。这时才确认归入 A，A 就应当重新入池。[两种时序的回放](../../tests/integration/hivememory_lab/replay/test_topics.py)可以写成完全相同的原文，却得到不同的池成员。差别在于[何时首次确认](./topic-system.md#5-有限的注意范围与长期存在的话题)，单看追加结果推不出这次算不算访问。

即使关闭三层记忆，这件事仍然成立。它需要有人决定何时沿用归属，有人保管尚未写回的登记，还要有一份能在重启后核对重交的时间线。只看话题有哪些方法，很难看出三项责任是否已经分清。

**架构 MVP 要验证的是，完成一件已有的业务最少需要哪些协作关系，拿掉一项能力后，其余业务还能否遵守自己的承诺。** 从空装配检验门面、书库和启停，再用话题接收检验归属、执行和持久化之间的关系，最后分别加入短期写作和感知。这个推演不要求产品增加新的运行模式，也不以恢复[已隔离的中期能力](../patchouli/README.md#43-开发线上装配的能力)为前提。

## 2. 从门面到一项业务

沿用 [Patchouli 的系统边界](../architecture/boundaries.md#6-patchouli-边界)。会话与授权归 Workspace，Gateway 提供路由选择，Patchouli 对实际归属和写成的事实负责。公共模型放在哪个包、存储实现是否与引擎共用，均不改变事实的归属。独立性可以在同一仓库、同一进程内检验。

| 位置 | 应当能从这里看清的事 |
|:---|:---|
| `PatchouliSystem` | 整个子系统的门面。协调启停、启动失败后的收尾、公开路由的挂载与卸载，以及周期工作的登记与撤销 |
| `PatchouliRuntime` | 按顶层配置选择能力，把所需的存储配置和共享依赖交给书库的装配函数。向组件注入依赖，持有局部总线并绑定处理者 |
| `MemoryLibrary` | Patchouli 的存储门面。持有已装配的逻辑 Store，统一负责开馆与闭馆，向使用方提供各自所需的库 |
| 公开 API 与应用服务 | 在授权范围内解释外部请求，经局部总线使用领域能力，按公开用例组装结果。桥接层负责将这些入口接到全局总线 |

### 2.1 空书库也能开馆

[书库的装配与开闭](../patchouli/memory-library.md#3-书库怎样装配与开闭)说明空书库、文件式 Profile 和话题库怎样工作。话题库已由书库开闭，话题运行时只处理执行顺序与在途工作。短期库仍由短期运行时开闭，它的写作队列同样需要收尾。下面的候选设计要检验，其余存储能否沿用这样的分工。

候选的最小系统只保留 `PatchouliSystem`、`PatchouliRuntime` 和一份 `MemoryLibrary`。即使没有业务组件、没有任何 Store，系统也能启动和停止，书库也能正常开馆和闭馆，无须创建目录、打开数据库或连接外部服务。

**书库统一管理 Patchouli 的存储资源，记忆分层描述各类材料的作用。** 话题保存原始证据，可以在三层记忆全部停用时单独装配。话题、Profile 和 Artifact 的 Store 都归书库管理，无须因此增加记忆层次。

### 2.2 同一个开关决定业务与存储的装配

以 [`patchouli.short_term.enabled`](../../src/hivememory/config/patchouli.py) 为例。顶层装配据此决定书库是否需要短期 Store、是否构造短期运行时。短期使魔常驻，依赖按需注入。书库和内部运行时无须各自维护启用开关。

- **未装配**时，不创建该 Store，不触碰它的存量文件，也不检查仅供它使用的外部服务。
- **已装配**时，开馆只初始化选中的存储。允许延迟打开的库可以等到首次访问时再打开相应文件。
- **初始化失败**时，保留具体故障，按该能力的失败约定处理。例如短期库打不开，短期读写应报告存储不可用，话题仍能接收交互。短期库可用但缺少写作者时，仍可读已有进展。

正常停止、启动中途失败或取消时，都由 `PatchouliSystem` 协调收尾。书库负责关闭已取得资源的 Store，使魔和各业务运行时不自行关库。

### 2.3 谁选择存储介质，谁管理存储资源

**装配时由书库的装配函数选择具体实现，运行时由 MemoryLibrary 管理 Store，由 Store 管理自己持有的 Storage。** Store 定义持久化的语义，Storage 实现具体介质上的读写。两者通过存储端口连接，Store 无须读取配置来选择后端。

话题库已经这样装配，由 [`FileTopicStorage`](../../src/hivememory/memory_library/topics/file_storage.py) 实现话题库的存储端口。短期库还没有。[当前装配](../../src/hivememory/patchouli/runtime/core.py)把具体存储交给[短期运行时](../../src/hivememory/patchouli/short_term/runtime.py)构造 Store。按上述分工，这一步应收回书库的 [`build_memory_library()`](../../src/hivememory/memory_library/library.py)。它根据传入的路径构造 [`SQLiteShortTermStorage`](../../src/hivememory/memory_library/short_term/sqlite_storage.py)，经 [`ShortTermStoragePort`](../../src/hivememory/memory_library/short_term/store.py) 注入 `ShortTermMemoryStore`，再把这个 Store 交给书库。

```text
MemoryLibrary
└── ShortTermMemoryStore       进展的编号、接续与写入结果核对
    └── SQLiteShortTermStorage  连接、表结构与事务
```

开馆时，书库通知短期 Store 打开，Store 通过端口初始化 Storage。闭馆时沿同一条路径释放连接。装配时由外部借给多个组件使用的共享资源，仍由原所有者最终释放。像 [Profile 文件](../../src/hivememory/memory_library/agent_profiles.py)这样按次读写、没有常驻连接的存储，也无须为统一形式增加开闭操作。

若中期库也采用这种分工，可由中期库自行协调记录与索引的初始化，避免书库与中期库同时持有底层连接。

## 3. 使魔决定做什么，运行时保证它能怎样执行

使魔（Familiar）沿用进程内微服务的出发点，按业务能力划分。内部运行时（Runtime）负责跨调用的执行环境和运行状态。仅仅需要持久化读写，配备使魔和书库提供的 Store 就可以成立。

| 角色 | 判断依据 | 以开头的交互为例 |
|:---|:---|:---|
| Familiar | 哪些条件改变业务选择，如何组织操作、解释结果和发起后续工作 | 已确认就沿用 A，只有首次确认才刷新池，实际新增后才考虑命名 |
| 内部 Runtime | 哪些执行资源和可变状态需要跨调用存活，怎样限制访问顺序与处理在途工作 | 维护待写回归属与近期话题，执行 LRU 换出，让同一轮的确认与接收依次执行 |
| Engine | 给定材料与规则，哪部分计算或策略可以独立实现、替换和比较 | 命名时由写作者根据给定材料生成标题与摘要。确认归属本身无须配一个引擎 |
| Store | 哪些事实需要持久化，重开或重交时仍要满足什么约束 | 保存话题与原文，核对同一交互的内容，返回首次写成的位置或报告冲突 |
| Storage | 如何在选定的介质上兑现这些约束 | 定位 Workspace 的文件、追加原文、维护可重建索引并释放目录锁 |

以[短期写作](../architecture/short-term-memory.md#43-写进展记录)为例，下面列出使魔执行一项业务时使用的依赖。

```text
ShortTermFamiliar
├── ShortTermRuntime       管理进展任务队列与消费者
├── ShortTermMemoryStore   由 MemoryLibrary 提供
└── 写作者（Engine）
```

书库打开短期库，具备写作条件后，短期运行时启动消费者。任务出队后，短期使魔从自己的库读取已有进展，经局部总线向话题请求原文，组织写作并追加进展。关停时先让消费者结束对库的使用，再由书库关库。使魔只需取得自己使用的 Store，无须持有整座书库或借用其他领域的运行时。

有状态的使魔也可以独立成立。[感知](../patchouli/perception.md#4-发现新增交互与划出进展范围)的游标和候选只用于接续扫描，划批交给引擎，话题与短期记忆的能力经局部总线取得。仅凭记忆分了三层，推不出需要三个运行时。

同样要区分两种组合。[话题列表和详情](../patchouli/README.md#公开结果由谁组装)怎样合并原文与进展，由公开用例决定。把划出的范围组装为进展生成任务，则属于感知自身的业务。两者都不需要为某个读者重新保存一份跨层状态。

## 4. 话题系统中，业务在哪里定义，在哪里执行

### 4.1 使魔看到一份逻辑话题库

[话题使魔](../../src/hivememory/patchouli/services/topics.py)给出 Workspace 归属和话题信息，决定何时建题，并获知这次是否新建。它不必先判断这个 Workspace 有没有目录，也不必理解首次建库与之后建题的差别。

[现在的话题库](../patchouli/memory-library.md#16-话题时间线独立保存的交互原文)就是这样一份逻辑库。[`TopicStore`](../../src/hivememory/memory_library/topics/store.py) 保证交互唯一性、顺序与范围读取的含义，定位文件、首次建库与复用已打开的连接都留在装配时选定的存储实现中。只读一个从未建题的 Workspace 不留下新库。以后改变物理分库方式，这些含义也应保留。

运行时也可以是库的使用方。话题使魔用这份库核对归属、追加交互，话题运行时用同一份库恢复和保存近期话题顺序。访问是否刷新话题池由使魔决定，哪些成员换出由运行时决定，两者都无需取得单个 Workspace 的物理库。

### 4.2 一次确认或接收在同一条线程上完成

若把查归属、建题、刷新池和追加拆成多次异步请求，中途就可能有另一次确认进入。把整套业务都移入 Runtime，又会让使魔只剩转发。话题系统现在按下面的分工运行（[Patchouli](../patchouli/README.md#34-话题时间线上的交互归属与话题池)第 3.4 节）。

1. 话题使魔定义一次同步的确认或接收操作。运行时负责接纳它，在话题线程上一次执行到底。只有在线程内才访问对应 Workspace 的运行状态和库。
2. 使魔先查待写回登记，再查时间线。已有归属就沿用，否则按目标确认或建题，确认成功才登记并访问池。接收时由库核对并追加，确认写成后才清除登记。追加结果不明时保留已确认的归属。
3. 调用方离开后，运行时仍等已接纳的操作及其结果处理完成。使魔根据实际建题和新增结果决定发布事件、启动命名。命名的选材和写回条件属于业务，任务去重与关闭属于运行时，模型调用留在话题线程之外。

**谁负责开闭与在哪条线程上执行，是两个问题。** [话题运行时](../../src/hivememory/patchouli/topics/runtime.py)提供有序执行环境，书库在这个环境中完成话题存储的开闭。关停时先结束可能取用原文的工作，等已接纳的确认、接收和命名收尾，再释放话题存储，最后退出线程。书库只借用“在这条线程上执行一步”的能力，不依赖上层 Runtime 的具体实现（[书库怎样装配与开闭](../patchouli/memory-library.md#3-书库怎样装配与开闭)）。短期库改由书库开闭时要回答同样的问题：写作消费者退出之后，是否还有别的读取可能用到它。

## 5. 怎样判断复杂度真的减少了

用同一轮交互改变一个条件，观察需要改动或依赖哪些组件。

| 变化 | 希望观察到的结果 |
|:---|:---|
| 不装配任何 Store，再只装配话题库 | 两次都能开馆和闭馆。后者能独立接收、重启后核对重交，全程不依赖短期库、中期库或 Qdrant |
| 更换短期库的存储介质 | 只需替换 Storage 并调整装配。书库的开闭流程、进展的编号与接续规则、使魔和队列都保持不变 |
| 改变话题的物理分库方式 | 确认、接收和命名的业务规则不动，业务侧看不到首次建库的分支 |
| 把 A 换出，再交回、重发和回读 | 待写回登记、池成员和已写成的事实各有归属。确认过的一轮仍写进 A，重发不重复追加，回读不改变池顺序 |
| 只改变什么算一次访问，或只改变池的淘汰规则 | 前者只需找到使魔中的业务判断，后者只需找到运行时维护池的逻辑 |
| 不装配写作者，或停用短期记忆 | 话题仍可接收和回读。已有进展能否读取只取决于短期库是否可用 |
| 从已写成的进展接续自动加工 | 感知通过局部能力发现新增材料，短期使魔组织写作，话题无需知道加工到哪里 |

### 话题库归书库之后，离线回放仍走同一套入口

[Lab 的话题回放](../../src/hivememory_lab/replay/topics.py)只打开给定目录下已有的一份库，线上则按 Workspace 定位存储。两者经过同一套书库、使魔与运行时，差异只在装配时选定的存储。以后调整存储或启停，这一点应当保持。用开头的两种时序对照池顺序、首次位置和接收时间，回放退出后应能立即重开原目录，期间不产生额外分库。
