---
title: Patchouli
status: current
owner: patchouli
scope: memory-and-knowledge-subsystem
code_paths:
  - src/hivememory/patchouli/
  - src/hivememory/memory_library/
  - src/hivememory/engines/perception/
  - src/hivememory/engines/generation/
  - src/hivememory/engines/memory_compiler/
related_contracts:
  - docs/contracts/subsystem-contracts.md
  - docs/contracts/routes-and-events.md
related_docs:
  - docs/system/composition.md
  - docs/system/configuration.md
last_reviewed: 2026-12-31
---

# Patchouli

Patchouli 管护 Agent 图纸、话题原文、短期进展与中期记忆。一个 Workspace 的交互和记忆由这个 Workspace 拥有，存取和加工由 Patchouli 负责。图纸由整个实例共享，使用权限由 Workspace 判定。见[资源归属](../architecture/decisions/0006-resource-ownership-and-workspace.md)和[身份与授权](../workspace/identity-and-authorization.md)。

## 当前实现

全局总线上有两组可选能力。调用方可以管理和解析图纸，也可以把封口的一轮交给指定话题或新话题，取得写入回执。公开接口只经局部总线请求使魔，各使魔负责自己的业务。宿主的 chat 和 Import Bus 尚未交付整轮，开启话题后也不会自动收录对话。chat 进入收尾且有输出时会保存会话，话题标识留空并报告交付失败。

**从一轮原文到一条进展。** 话题库保留整轮并交出各话题的末位。感知比较两次观测，只读新增的原文划出范围，周期检查把同一话题新结束的范围整批交给控制器，排在已有任务之后。消费者逐项取材，经模型写成进展，由进展库核对接续。即使再没有新请求，停顿到期的历史也能被处理。整条链路在 Patchouli 内部运行，没有生成或读取进展的公开路由。

| 想了解什么 | 去哪里看 |
|---|---|
| 原文、进展、正式记忆与图纸分别怎样保存和恢复 | [书库](./memory-library.md) |
| 哪些整轮现在可以写成一条进展，怎样避免重复计量 | [感知](./perception.md) |
| 每批怎样执行，写作失败后如何接续 | [生成](./generation.md) |
| 同一份资料给不同消费者看时，哪些信息要保留 | [材料编译](./memory-compiler.md) |

中期记录库可独立读写，也能选装检索索引。中期生成、对外检索、沉淀、休眠和复活尚未接入。拆除前的设计只供[历史对照](../archive/legacy-architecture/README.md#patchouli-重建前)。

## 配置决定装配哪些业务

独立实例和完整宿主都构造同一个 `PatchouliSystem`。必需输入只有 Patchouli 配置段和全局总线。默认不选任何库，可以空馆启停，不创建存储文件。下表列出已经装配的依赖能提供什么，具体开关、路径和默认值见 [System 配置](../system/configuration.md#patchouli)。

| 选用的能力 | 所需依赖 | 能做什么 |
|---|---|---|
| 图纸 | 图纸库 | 新建、修改、删除、列出、按别名解析 |
| 话题 | 话题库 | 接收整轮，内部还可查归属列表、各话题的末位和读原文 |
| 短期进展 | 进展库 | 独立存取进展，向内部交付各话题的已写位置、已安排位置与按编号读出的条目；没有自动加工时已安排与已写相同 |
| 中期记录 | 中期库 | 读写正式记忆。加上 Qdrant 与嵌入配置可搜相似内容 |
| 进展规划 | 话题库和进展库 | 按一次观测划分各话题，不推进、不调用模型 |
| 单条写作 | 同样两座库、模型选择、模型服务与模型解析入口 | 按给定范围取材并写成一条，不依赖规划 |
| 自动加工 | 规划和写作同时可用，周期维护配置开启扫描，并提供调度器 | 登记检查、接纳任务、启动消费者 |

选用规划或写作却缺库时，构造立即失败，不代开其他业务。选用写作才解析一次模型，缺依赖或找不到模型也在开馆前失败。独立调用方省略周期维护配置，或宿主关闭扫描，规划和写作就各自可用，控制器、队列和周期任务都不创建。请求自动加工时调度器必须可用，间隔必须大于零。

**使魔始终装配，路由跟随提供方。** 图纸、话题、短期与感知使魔随实例跨启停复用。构造时只选出能服务的绑定，启停时才实际挂载和撤下。关闭感知后，两座库各自的读取仍可用。缺少提供方时，请求得到路由未注册的错误。健康状态只区分空馆（`empty`）、已开馆（`ok`）和已装配但未运行（`stopped`），不承诺索引在线。

### 独立运行与接入宿主是同一个入口

例如，只装配图纸就能把管理者保存的内容交给执行端，不用启动 Gateway、Alice 或 Workspace。传入空的临时目录运行下例。

```python
from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.config.patchouli import PatchouliConfig
from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.patchouli.system import PatchouliSystem


async def try_agent_profiles(root_dir: str) -> None:
    config = PatchouliConfig.model_validate(
        {
            "agent_profiles": {"enabled": True},
            "memory_library": {"agent_profiles": {"root_dir": root_dir}},
        }
    )
    bus = GlobalSystemBus()
    patchouli = PatchouliSystem(config=config, global_bus=bus)
    await patchouli.start()
    try:
        await bus.request(
            PatchouliRoutes.AGENT_PROFILE_CREATE, agent_id="reviewer", fields={"title": "审查员"}
        )
        profile = await bus.request(PatchouliRoutes.GET_AGENT_PROFILE, "reviewer")
        print(profile.title)  # 审查员
    finally:
        await patchouli.stop()
```

**自行装配的调用方可以直接请求局部路由。** `PatchouliSystem.local_bus` 交出这个实例自己的局部总线，跨启停是同一条，只在运行期间挂着启用的业务的路由。调用方只请求已挂载的路由，不在上面注册、替换或撤下处理者；总线本身不做权限隔离，接入宿主时其他子系统仍只经全局总线的公开路由请求（[边界原则](../architecture/boundaries.md#2-边界原则)）。构造时给出的 `clock` 只交给话题库，作为建题与首次接收一轮的取时，缺省用系统时间；进展库与感知照旧各自取时。需要重现历史接收时刻的调用方在每次交付之前设定它。

Lab 的[话题原文导入与短期进展回放](../help/lab-replay.md)就这样组合：导入只开话题库并逐轮设定接收时刻，预览再开感知与一座进展库（空的临时库或某次运行的库），写作另开单条写作，回查只开进展库。它自己选定观测时刻、构造观测并请求规划，把结束的段逐项交给单条写作，不请求周期检查。

## 图纸管理与解析

管理者可列出、增删和修改自定义图纸。修改只合并给出的字段，标识不变。管理经 Workspace 的 root API 授权，执行时的解析由任务进程或 CALL 在请求前授权。图纸不随 Workspace 切换，也不授予任何操作权限。

任务进程与 CALL 都经同一条解析路由取图纸。每次直接读文件，下一次解析就能看到修改。

| 给出的名字 | 结果 |
|:---|:---|
| 没有给出、只有空白，或 `default`、`omni_doll` | 内置图纸 `OMNI_DOLL_PROFILE`，每次交出独立的副本，不读文件 |
| 一份启用的自定义图纸 | 文件中的图纸，不带保存时间 |
| 没有对应的文件 | `ResourceNotFoundError` |
| 文件不合格 | `ProfileResolutionError(reason="invalid_config")` |
| 图纸的 `enabled` 为假 | `ProfileResolutionError(reason="profile_disabled")` |

停用的图纸仍能列出和修改。任务进程加载停用图纸会在准备阶段失败，CALL 会报告目标不可用。指定的图纸不可用时不会换成内置图纸，以免把回答误归给另一个 Agent。文件校验和损坏处理见[图纸库](./memory-library.md#图纸文件)。

## 接收一轮交互

调用方决定目标并封口一轮，Patchouli 核对操作身份后交给话题使魔。只有目标 Workspace 所有者名下保留的 `system` 可以提交。交互中的参与者记录谁在场，不用于授权。话题保留本轮使用的附件资料，[附件工作集](../workspace/assets.md#3-身份与归属)仍归 Workspace 管护。

已有话题按原顺序追加。`NEW_TOPIC` 要求新开话题，标题留空，摘要取首条用户消息的前 500 个字符，没有用户消息则留空。目标为空或格式不合法时，即使重交也拒绝。合法目标只在还没有归属时用于选题。写成后以回执中的话题、位置与首次收下的时间为准。

例如，一轮已经写入 A，回执丢失后又要求新开话题。重交同一个标识和内容会交回 A 的原位置，`appended=False`，不会多写一轮。内容冲突或跨 Workspace 交付会失败。存储出错时结果可能不明，重启后只有写成的原文能证明归属。提前登记、重交和文件恢复的细节见[话题库](./memory-library.md#话题原文)。

## 启动、停止与中断

同一实例顺序启停，运行中重复启动、停止后再次停止都安全。若要中断启动，先取消启动任务并等待它退出。

1. 开馆并挂载局部路由，让内部读写先可用。
2. 有自动加工时启动消费者，再挂载公开路由，最后向借来的调度器登记检查。公开路由或周期任务同名被占用时启动失败，不覆盖原有处理者。
3. 停止先撤销自己的周期登记与公开路由，阻止新工作进入。等消费者结束才撤下局部路由、清空感知的观测与残余、闭馆。这样已经领取的写作等待模型时仍能使用两座库。单独经局部总线发起写作的内部调用方要先等写作退出。

启动中断按相同顺序清理已取得的资源，清理错误记入日志，向调用方传出原始失败或取消。停止等待被取消也要等消费者退出。全局总线、模型服务和调度器由提供方管理，[宿主](../system/composition.md)负责它们和各子系统之间的启停顺序。

## 参考

- [公开路由](../../src/hivememory/patchouli/contracts/public_routes.py)与[局部路由](../../src/hivememory/patchouli/contracts/local_routes.py)分别给出调用边界。其他子系统只导入公开契约。
- [门面](../../src/hivememory/patchouli/system.py)管理启停，[内部装配](../../src/hivememory/patchouli/runtime.py)选择[路由绑定](../../src/hivememory/patchouli/route_bindings.py)。见[配置组合与启停测试](../../tests/unit/patchouli/test_system.py)。
- [图纸解析](../../src/hivememory/patchouli/services/agent_profiles.py)与[交互接收](../../src/hivememory/patchouli/application/topics.py)分别由[图纸测试](../../tests/integration/patchouli/test_agent_profiles.py)和[整轮交付测试](../../tests/integration/patchouli/test_topics.py)验证。
