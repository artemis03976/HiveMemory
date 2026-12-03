"""Patchouli 感知使魔：维护话题池中的话题。

感知是 Patchouli 中接收交互、维护话题的部分。它维护的对象叫话题（topic，即短期记忆）：一段讨论
或一项工作接收到的全部交互。话题的内容在 ``ShortTermMemoryStore``（每个话题一条只追加的日志，
随时落盘），进程内的驻留记录与占用在 ``TopicWorkingSet``，算法在 ``MemoryPerceptionEngine``；
本服务编排它们，不另存状态。

话题离开话题池有两种方式：退役，先沉淀还没有沉淀的交互，日志保留到最后一次沉淀完成；删除，
不沉淀，日志立即删除。沉淀是把话题的交互交给记忆生成，话题留在话题池。话题停下一段时间后只
沉淀、不退役：用户会断断续续地回到同一件事，停下就退役会把连续的工作切成几个话题。

话题的位置
==========

每个位置都是“处理到第几轮”，即覆盖到的交互数。日志里有四个，是 ``TopicData`` 的属性：
``interaction_count``、``folded_until``、``recorded_until`` 与 ``settled_until``；进程内有两个，
在驻留记录 ``ResidentTopic`` 上：``settling_until``（在途沉淀）与 ``progress_failed_until``
（写进展记录失败）。它们彼此独立推进，都不切分材料：沉淀总是冻结全部交互与折叠记录。

触发表
======

每个触发写四项：看什么、做什么、推进哪个位置、失败与关闭时怎样。

写进展记录与沉淀由同一个话题扫描（调度任务 ``perception_scan`` 调用 ``scan_topics_once``）检查：
每个没有被占用的驻留话题先看写进展记录、再看沉淀，两者用同一条规则（``_advance_reason``）判断
自己的位置该不该往前推：位置之后有交互，并且话题停下够久，或这些交互积够了。停下多久是驻留记录
的同一个访问时间；积了多少是这些轮次写入时的 token 估算之和。连续进行、从不停下的话题因此也会
写进展记录、也会沉淀。两组阈值都是写进展记录的更小：``progress_record_after_seconds`` 比
``settle_after_seconds`` 短，``progress_record_after_tokens`` 比 ``settle_after_tokens`` 小，沉淀时
通常已经写过一条进展记录；按量的阈值不超过折叠阈值（配置加载时校验），折叠时还没整理、还没沉淀
而只剩摘要的部分因此少一些。两个维度推进的是同一个位置，刚因一个维度生成过，另一个维度从这个
位置之后重新算，同一段不会再生成一次。

接收一轮交互（``receive_interaction``，交互提交队列调用）
    看什么：目标是不是新话题；新话题时池是否已满。
    做什么：池满时先让最久没用的话题退役（见“池满时为新话题腾位置”），建立新话题（见“新话题的
        标题与摘要”）；取 lease 追加这一轮，话题正被占着（折叠或沉淀中）时排队等；刷新访问时间。
        写入之后工作视图超过折叠阈值时开始一次折叠（见“折叠”），否则话题还没有命名时开始一次
        命名（见“命名”）；这一轮的结果不等它们。
    推进：``interaction_count``。
    失败：确定目标话题（含为新话题腾位置）超过时限时以超时失败，排队等 lease 不计入这个时限，
        等待的上限由占着话题的那件事自己的时限决定；池满且全部话题正被占用时以
        ``TopicBusyError`` 失败，提交队列稍后重试（有次数上限）；目标话题已不在池中时以
        ``ResourceNotFoundError`` 失败，提交方可以重新路由后再交，排队期间话题被退役或删除也是
        这样。追加这一轮是最后一个可能失败的步骤，失败时这一轮没有写入；已经建立的新话题没有
        交互，由话题扫描退役。

折叠（``fold_topic``，接收一轮交互之后作为话题的维护开始）
    看什么：工作视图的 token 是否超过折叠阈值，轮数是否多于保留的最近几轮；同一话题已有一件
        维护在做、或维护已关闭时这一次不开始。
    做什么：取 lease（话题正被占着时排队等），在等摘要的整个期间占着它，为工作视图除最近几轮
        外的轮次写这一次的摘要，追加一条折叠记录；此前的折叠记录与交互记录都不变。写下时发出
        ``topic.folded``。
    推进：``folded_until``。
    失败：摘要模型超时、提供商失败或输出不合格时，这一次的摘要只有标题与规则抽取的部分，折叠
        照常提交；其他错误使这一次失败、不折叠，记日志并发出失败的 ``topic.folded``，下一次
        接收交互时重新判断。已退役或删除时直接结束。关闭时进行中的被取消，什么也不写。

写进展记录（话题扫描开始一件话题的维护，``write_progress_entry`` 执行）
    看什么：``progress_failed_until`` 小于 ``interaction_count``；``recorded_until`` 该往前推，
        阈值是 ``progress_record_after_seconds`` 与 ``progress_record_after_tokens``。没有写进展
        记录的模型时不写。
    做什么：开始一件维护，扫描不等它写完；执行时不取 lease，交互因此不等它；以旧进展记录与
        ``recorded_until`` 之后的交互写一条，写完才追加，追加时发出 ``topic.progress_recorded``；
        不刷新访问时间。这些交互的开头已经被折叠时（``recorded_until`` 小于
        ``folded_until``），被折叠的部分只给覆盖它们的折叠记录的摘要，其后给原文：写进展记录
        与记忆生成读同一个工作视图，材料长度都由折叠阈值约束。
    推进：``recorded_until``，推进到生成开始时的 ``interaction_count``。
    失败：生成失败时记下 ``progress_failed_until``，记日志并发出失败的
        ``topic.progress_recorded``，有新交互之前不再写，否则提供商故障时每一轮都会再写一次；
        生成期间话题退役或删除时这一条不记。话题已有一件维护在做、或维护已关闭时这一轮不开始。
        关闭时进行中的被取消，什么也不写。

命名（``name_topic``，接收一轮交互之后作为话题的维护开始）
    看什么：话题还没有命名（``TopicData.named`` 为假）；同一话题已有一件维护在做（含这一轮刚开始
        的折叠）、或维护已关闭时这一次不开始。没有命名的模型时不命名。
    做什么：不取 lease，交互因此不等它；以话题最先几轮的用户消息与回复写出标题与一句话摘要，写完
        才追加一条命名记录，读回的标题与摘要从此是命名写下的；追加时发出 ``topic.named``。不刷新
        访问时间。话题只命名一次，之后不随进展改写。
    推进：没有位置，话题从此算已经命名。
    失败：模型失败或输出不合格时不写，记日志并发出失败的 ``topic.named``，话题保持建立时的标题与
        摘要；下一轮交互应用之后它仍未命名，再做一次，不另做重试，话题扫描也不补做。命名期间话题
        退役或删除时不记。关闭时进行中的被取消，什么也不写。

沉淀（话题扫描）
    看什么：``settled_until`` 与 ``settling_until`` 中较远的那个该往前推，阈值是
        ``settle_after_seconds`` 与 ``settle_after_tokens``。停下够久时触发原因记为
        ``IDLE_TIMEOUT``，同时积够了也一样；没停下够久、只是积够了时记为 ``VOLUME_THRESHOLD``。
        从没接收过交互的空话题没有材料，只看停下够不够久。
    做什么：取 lease，冻结全部交互与折叠记录交给生成队列，话题留在池中，访问时间不变，话题停下
        的同一段时间里因此不会反复沉淀。从没接收过交互（为写入预先建立、这一轮却没有交互）：
        退役，日志直接删除。
    推进：``settling_until``。协调器在材料里没有可生成的轮次时不建任务，这时直接推进
        ``settled_until``；工作视图总保留最近几轮，正常不会走到这一支。
    失败：接纳失败（任何异常）时只记日志，话题原样保留，下一轮再看；正被占用时这一轮跳过。

池满时为新话题腾位置（``_retire_lru_for_new_topic``，接收交互或 ``prepare_topic`` 建新话题时）、
手动沉淀并退役（``settle_and_retire_topic``）
    看什么：``settled_until`` 与 ``settling_until`` 中较远的那个之后有没有交互；池满时还看哪个
        话题最久没用、没有被占用。
    做什么：取 lease；有新交互先沉淀，然后退役：写退役记录，离开话题池，日志保留到最后一次沉淀
        完成；已经没有未沉淀的交互时直接删除日志。池满时从最久没用的话题开始，一直退役到池有
        空位。
    推进：话题退役，进程内的两个位置随驻留记录一起删除；生成队列没有为它建任务时先推进
        ``settled_until``，日志随即删除。
    失败：接纳失败时话题原样保留、错误交给调用方：池满时这一轮交互或话题准备失败；手动时队列
        已满或已停止报为 ``TopicSettleAdmissionError``。全部候选正被占用、或手动的目标正被占用时
        以 ``TopicBusyError`` 失败；手动的目标不存在时以 ``ResourceNotFoundError`` 失败。

沉淀到达终态（``record_settled``，生成控制器经本地路由调用）
    看什么：话题在池中还是已经退役。
    做什么：记下这次沉淀覆盖到第几轮；话题已经退役、这一次之后再没有未沉淀的交互时删除日志。
    推进：``settled_until``（只往前），清除不超过它的 ``settling_until``。
    失败：成功、失败与用户取消都记，关闭时丢弃的不记，由生成控制器判断；话题已被删除时不记。
        记不下（磁盘错误）时生成控制器只记日志，位置没有推进，这段交互以后会再沉淀一次。

删除（``delete_topic``）
    看什么：话题是否正被占用。
    做什么：取 lease，删除日志与驻留记录，不沉淀；已经接纳的沉淀照常执行，完成时不再记下。
    推进：没有，话题不在了。
    失败：话题正被占用或不存在时报告没有删除（``removed=False``）。

启动（``ShortTermMemoryStore.load``、``restore_topics``、``resettle_retired_topics``）
    看什么：日志。
    做什么：重放日志读回话题池，按最近写入的先后登记驻留，访问时间从读回时开始计算；超过驻留
        容量（容量在两次运行之间调小）的话题也全部读回，之后建新话题时逐个退役，未沉淀的交互
        不丢。已经退役、沉淀都已完成的日志删除；生成队列启动之后，重新发起退役话题没有完成的
        最后一次沉淀。
    推进：日志里的四个位置照原样读回，进程内的两个从 0 开始。
    失败：读不回的日志移进 rejected 文件，这个话题不读回；最后一次沉淀没有被接纳时日志保留到
        下次启动。

关闭、崩溃
    看什么：无。
    做什么：关闭时停掉话题扫描，再关闭话题维护（进行中的取消），然后让交互提交队列排空：正在
        等折叠的交互要等折叠被取消、放开 lease 之后才能写入；生成队列中还没开始写入记忆的沉淀
        丢弃，已经开始写入的写完并记下位置；话题不沉淀、不另外保存（日志随时落盘）。崩溃时
        进程内的一切同样丢失。
    推进：日志停在上一次记下的位置。
    失败：重启后池中的话题由话题扫描重新沉淀，退役的话题在启动时重新发起最后一次沉淀。

新话题的标题与摘要
==================

新话题建立时，标题是“新建话题”，摘要是这一轮的用户消息，压成一行、截到话题池节选的长度；用户
消息为空时摘要为空。接收交互与为写入预先确定话题两条路都这样建立：路由凭候选话题的标题与摘要
认出它，这一轮的用户消息是建立时手上对这个话题仅有的描述。话题收到第一轮交互之后由命名替换
这两项（见“命名”）。为写入预先建立的话题要到这一轮的交互应用之后才命名，这段时间里其他会话的
路由、这条写入的材料与来源记录读到的都是建立时的这两项。

lease
=====

lease 是同一话题的占用权（``TopicWorkingSet``）。取得有两种方式：接收交互与折叠排队等
（``acquire_waiting``，先来先到，放开时直接交给排在最前的等待者）；沉淀、删除与为新话题腾位置只试
一次（``acquire``），取不到时以 ``TopicBusyError`` 报告、在扫描中跳过这个话题，或报告没有删除。
它保护先读话题、跨 await 等待、再按读到的内容
写回的操作，不与同一话题的另一个这类操作或一轮交互的追加交错：折叠在等待摘要期间、沉淀在等待
接纳期间一直持有它，写回时读到的前提（折叠的前缀、冻结的交互数、退役时没有漏掉的交互）因此仍然
成立。

取 lease 的是接收交互（追加这一轮时）、折叠、沉淀（整个接纳期间，含随后的退役）与删除。不取
lease 的四项，以及为什么不需要：

- 写进展记录：只往后追加。这一条必须从 ``recorded_until`` 开始，只有写进展记录会推进它，同一
  话题同时至多一项维护，存储在追加时校验这一点；生成期间话题退役或删除时存储找不到它，这一条
  不记。
- 命名：只往后追加一条命名记录，只读已经收到的轮次，不改交互、折叠与沉淀；同一话题同时至多一项
  维护，两次命名不会交错；命名期间话题退役或删除时存储找不到它，这一次不记。
- 记下本话题生成的记忆：只往一个与交互、折叠和沉淀位置都不相交的集合里加。
- 记下沉淀完成：``settled_until`` 只往前推进。

后两项与沉淀的接纳交错时，存储总是在最新的读取值上套用，谁也不覆盖谁。存储自己的锁
（``ShortTermMemoryStore`` 内部）只在每一次读写时持有，保证“读当前值 → 套用 → 追加 → 替换”不被
另一次读写打断；它不跨 await，与 lease 是两把锁。
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal

from hivememory.components.events.bus import NullRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.components.work_queue import WorkQueueCapacityError, WorkQueueStoppedError
from hivememory.core.contracts.runtime_events import RuntimeEventType
from hivememory.core.errors import ResourceNotFoundError
from hivememory.core.models import (
    ActorIdentity,
    LogicalBlock,
    TopicData,
    WorkspaceAssetRef,
    WorkspaceIdentity,
    topic_excerpt,
)
from hivememory.core.protocol.models import InteractionPayload
from hivememory.engines.perception.fold_summary import FoldSummaryWriter
from hivememory.engines.perception.memory_perception_engine import MemoryPerceptionEngine
from hivememory.engines.perception.models import TopicSettleMaterial, TriggerReason
from hivememory.engines.perception.topic_writer import TopicWriter
from hivememory.patchouli.contracts.errors import TopicBusyError, TopicSettleAdmissionError
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.contracts.topic_management import TopicDeleteResult, TopicSettleResult
from hivememory.patchouli.control.memory_generation.models import MemoryGenerationTask
from hivememory.patchouli.runtime.bus import PatchouliBus
from hivememory.patchouli.services.topic_working_set import TopicWorkingSet

if TYPE_CHECKING:
    from hivememory.config.patchouli import MemoryPerceptionConfig
    from hivememory.memory_library.stores import ShortTermMemoryStore
    from hivememory.memory_library.topic_log import TopicRetiredRecord

logger = logging.getLogger(__name__)


def _elapsed_ms(started: float) -> int:
    return round((time.monotonic() - started) * 1000)


# 每种话题维护的事件类型与失败时的原因码；开始、写下与失败发的是同一类事件，结局在 status。
_MAINTENANCE_EVENTS: dict[str, tuple[RuntimeEventType, str]] = {
    "fold": (RuntimeEventType.TOPIC_FOLDED, "topic_fold_failed"),
    "progress_entry": (RuntimeEventType.TOPIC_PROGRESS_RECORDED, "progress_record_failed"),
    "naming": (RuntimeEventType.TOPIC_NAMED, "topic_naming_failed"),
}


class PerceptionFamiliar:
    """感知业务门面：编排话题的存储、驻留记录与算法，规则见模块说明的触发表。

    折叠摘要的写作者与话题的写作者（写进展记录与命名）由这里直接持有；``topic_writer`` 为
    ``None`` 表示没有写进展记录与命名的模型，话题不写进展记录，保持建立时的标题与摘要。

    话题的建立、沉淀或退役、不沉淀的删除、写下一条折叠记录、一条进展记录与命名各发一个
    ``topic.*`` 事件，折叠、写进展记录与命名失败时也发；这三种维护开始时还先发一次同类事件，
    结局为 ``started``。没有写下东西的维护只有这一个，例如关闭时被取消，或维护期间话题离开了
    话题池。外面据此知道一件维护是否还在做。事件只是旁路观测，发布失败不影响话题的存储与沉淀。

    折叠、写进展记录与命名作为话题的维护在这里执行：每个话题至多一件在做，关闭时由
    :meth:`close_maintenance` 取消。
    """

    def __init__(
        self,
        *,
        engine: MemoryPerceptionEngine,
        fold_summary_writer: FoldSummaryWriter,
        topic_writer: TopicWriter | None,
        store: ShortTermMemoryStore,
        working_set: TopicWorkingSet,
        bus: PatchouliBus,
        config: MemoryPerceptionConfig,
        runtime_events: RuntimeEventPublisher | None = None,
        apply_timeout_seconds: float = 30.0,
    ) -> None:
        if apply_timeout_seconds <= 0:
            raise ValueError("apply_timeout_seconds must be greater than 0")
        self._engine = engine
        self._fold_summary_writer = fold_summary_writer
        self._topic_writer = topic_writer
        self._store = store
        self._working_set = working_set
        self._bus = bus
        # 话题扫描的阈值（写进展记录与沉淀各有停下的秒数与积累的 token）在每次扫描时读取，配置
        # 对象被原地改写后下一次扫描即按新值判断。
        self._config = config
        self._events = (runtime_events or RuntimeEventPublisher(NullRuntimeEventSink())).scoped(
            subsystem="patchouli", component="perception"
        )
        # 接收一轮交互时，等话题以外的步骤的时限。
        self._apply_timeout_seconds = apply_timeout_seconds
        # 每个话题至多一件在做的维护（折叠、写一条进展记录或命名）。
        self._maintenance: dict[tuple[WorkspaceIdentity, str], asyncio.Task[None]] = {}
        self._maintenance_closed = False

    # ========== 接收交互 ==========

    async def receive_interaction(
        self,
        payload: InteractionPayload,
        *,
        belong_to: WorkspaceIdentity,
        from_actor: ActorIdentity,
        target_topic_id: str = "NEW_TOPIC",
        interaction_id: str | None = None,
        asset_refs: tuple[WorkspaceAssetRef, ...] = (),
    ) -> str:
        """把这一轮与首次使用的附件绑定追加到目标话题，返回真实 topic_id；触发规则见模块说明的
        触发表：接收一轮交互。

        追加必须是最后一个可能失败的步骤：提交队列只允许没有成功的交互重新提交，同一轮因此不会
        写入两次，在追加之后加入可能失败的步骤会破坏这一点。目标为 ``NEW_TOPIC`` 时以这一轮的用户
        消息建立话题。话题正被占着时排队等；写入之后需要折叠就开始一次折叠，否则话题还没有命名就
        开始一次命名，这一轮的结果不等它们。
        """
        logger.debug(
            "PerceptionFamiliar 接收一轮交互: interaction_id=%s target_topic_id=%s",
            interaction_id,
            target_topic_id,
        )
        block = self._engine.build_block(payload, from_actor)
        async with asyncio.timeout(self._apply_timeout_seconds):
            topic_id = await self._ensure_topic(
                belong_to,
                target_topic_id,
                created_by="interaction",
                user_message=block.user_message,
            )

        # 话题正被折叠或沉淀占着时排队等它做完；等待不计入上面的时限，否则一次较长的折叠会让排在
        # 后面的交互超时失败。
        lease = await self._working_set.acquire_waiting(belong_to, topic_id)
        try:
            written = self._store.append_interaction(
                belong_to,
                topic_id,
                block=block,
                asset_refs=asset_refs,
                interaction_id=interaction_id,
                model_used=payload.model_used,
            )
            self._require_leased_topic(written, topic_id)
        finally:
            self._working_set.release(lease)

        self._working_set.touch(belong_to, topic_id)
        self._start_fold_if_needed(belong_to, topic_id)
        # 刚开始了折叠时，同一话题至多一件维护，这次命名不开始，留到下一轮交互之后。
        self._start_naming_if_needed(belong_to, topic_id)
        return topic_id

    def _start_fold_if_needed(self, belong_to: WorkspaceIdentity, topic_id: str) -> None:
        """一轮交互写入之后，工作视图超过折叠阈值就开始一次折叠，不等它结束。

        这一轮已经写入，应用的结果是成功：判断出错只记日志，不让写入的这一轮变成失败、被提交方
        重新提交而写入两次。
        """
        try:
            needed = self.needs_fold(belong_to, topic_id)
        except Exception:
            logger.exception("交互写入之后判断是否需要折叠失败: topic_id=%s", topic_id)
            return
        if needed:
            self._start_maintenance(belong_to, topic_id, "fold")

    def _start_naming_if_needed(self, belong_to: WorkspaceIdentity, topic_id: str) -> None:
        """一轮交互写入之后，话题还没有命名就开始一次命名，不等它；触发规则见模块说明的触发表：
        命名。"""
        if self._topic_writer is None:
            return
        topic = self._store.get(belong_to, topic_id)
        if topic is not None and not topic.named:
            self._start_maintenance(belong_to, topic_id, "naming")

    async def prepare_topic(
        self,
        target_topic_id: str,
        user_message: str,
        belong_to: WorkspaceIdentity,
    ) -> str:
        """为写入预先确定话题：确保目标话题存在并刷新访问时间，返回真实 topic_id；建新话题时的
        规则见模块说明的触发表：池满时为新话题腾位置。``user_message`` 是这一轮的用户消息，
        建新话题时用作它的摘要。
        """
        topic_id = await self._ensure_topic(
            belong_to,
            target_topic_id,
            created_by="prepare",
            user_message=user_message,
        )
        self._working_set.touch(belong_to, topic_id)
        return topic_id

    # ========== 沉淀 ==========

    async def _settle_topic(
        self,
        belong_to: WorkspaceIdentity,
        topic_id: str,
        *,
        reason: TriggerReason,
        retire: bool,
        raise_on_admission_failure: bool,
    ) -> tuple[bool, MemoryGenerationTask | None]:
        """取 lease → 冻结材料 → 等待接纳 → 记下在途或退役；触发规则见模块说明的触发表：沉淀、
        池满时为新话题腾位置、手动沉淀并退役，三者共用这一段。

        ``retire`` 决定接纳之后话题是否退役；``raise_on_admission_failure`` 为假时接纳失败只记
        日志、返回未完成。``reason`` 只作为材料的 provenance 标签，不驱动分支。

        两把锁：等待接纳的整个期间持有话题的 lease，同一话题的交互、折叠、删除与另一次沉淀都进
        不来；存储的锁只在每一次读写时持有，不跨这次等待。
        返回 (这次沉淀或退役是否完成, 已接纳的生成任务或 None)。
        """
        lease = self._working_set.acquire(belong_to, topic_id)
        if lease is None:
            raise TopicBusyError(f"topic '{topic_id}' 正忙，无法开始沉淀")
        try:
            topic = self._store.get(belong_to, topic_id)
            if topic is None:
                self._working_set.remove(belong_to, topic_id)  # 清理陈旧驻留条目
                return False, None
            # 冻结材料：字段转换与没有材料的判断收口在数据模型内。
            material = TopicSettleMaterial.from_topic_data(
                topic,
                belong_to=belong_to,
                reason=reason,
                retires_topic=retire,
                settled_until=self._settled_or_settling_until(belong_to, topic),
            )
            if material is None:  # 已沉淀与在途的沉淀覆盖了全部交互，不触发生成
                if not retire:
                    return False, None
                self._retire_topic(belong_to, topic_id, reason)
                self._emit_topic_settled(
                    belong_to, topic_id, reason, generation_submitted=False, retired=True
                )
                return True, None

            # 持有 lease 等待生成队列接纳。
            try:
                generation_task = await self._bus.request(
                    PatchouliLocalRoutes.GENERATION_SUBMIT_SETTLEMENT, material
                )
            except Exception:
                if raise_on_admission_failure:
                    raise
                logger.warning(
                    "沉淀材料没有被生成队列接纳，话题保留: topic_id=%s, reason=%s",
                    topic_id,
                    reason.value,
                    exc_info=True,
                )
                return False, None

            # lease 持有期间交互记录不会变化，冻结的交互数就是这次沉淀覆盖到的位置。
            settling_until = len(material.interactions)
            if generation_task is None:
                self._store.append_settled(belong_to, topic_id, settled_until=settling_until)
            else:
                self._working_set.mark_settling(belong_to, topic_id, settling_until)
            if retire:
                self._retire_topic(belong_to, topic_id, reason)
            self._emit_topic_settled(
                belong_to, topic_id, reason, generation_submitted=True, retired=retire
            )
            return True, generation_task
        finally:
            self._working_set.release(lease)

    def _retire_topic(
        self, belong_to: WorkspaceIdentity, topic_id: str, reason: TriggerReason
    ) -> None:
        """让话题退役：写退役记录、保留日志，或直接删除日志；规则见模块说明的触发表。

        调用方持有 lease。“沉淀都已完成”看 ``has_unsettled_interactions``，它只认日志里的
        ``settled_until``：在途的沉淀算作没有完成，日志因此保留到它到达终态。
        """
        topic = self._store.get(belong_to, topic_id)
        if topic is not None and topic.has_unsettled_interactions:
            self._store.retire(belong_to, topic_id, reason=reason)
        else:
            self._store.delete(belong_to, topic_id)
        self._working_set.remove(belong_to, topic_id)

    async def settle_and_retire_topic(
        self, belong_to: WorkspaceIdentity, topic_id: str
    ) -> TopicSettleResult:
        """手动沉淀并退役指定话题；触发规则见模块说明的触发表：手动沉淀并退役。

        返回的 ``generation_task_id`` 是被接纳的沉淀任务，没有新交互、直接退役时为空。
        """
        if self._store.get(belong_to, topic_id) is None:
            raise ResourceNotFoundError(details={"resource": "topic", "topic_id": topic_id})
        try:
            completed, task = await self._settle_topic(
                belong_to,
                topic_id,
                reason=TriggerReason.MANUAL_SETTLE,
                retire=True,
                raise_on_admission_failure=True,
            )
        except (WorkQueueCapacityError, WorkQueueStoppedError) as exc:
            raise TopicSettleAdmissionError(
                f"沉淀材料接纳失败，话题内容已保留，可重试: {topic_id}"
            ) from exc
        if not completed:
            raise ResourceNotFoundError(details={"resource": "topic", "topic_id": topic_id})
        return TopicSettleResult(
            topic_id=topic_id, generation_task_id=task.task_id if task else None
        )

    # ========== 折叠 ==========

    def needs_fold(self, belong_to: WorkspaceIdentity, topic_id: str) -> bool:
        """工作视图超过折叠阈值且有可折叠的旧前缀时为真；话题不存在时为假。"""
        topic = self._store.get(belong_to, topic_id)
        return topic is not None and bool(self._blocks_to_fold(topic))

    async def fold_topic(self, belong_to: WorkspaceIdentity, topic_id: str) -> bool:
        """折叠话题的工作视图，返回是否写下了一条折叠记录；触发规则见模块说明的触发表：折叠。

        话题正被占着时排队等，拿到之后在等摘要的整个期间占着它。
        """
        lease = await self._working_set.acquire_waiting(belong_to, topic_id)
        try:
            return await self._fold_if_needed(belong_to, topic_id)
        finally:
            self._working_set.release(lease)

    def _blocks_to_fold(self, topic: TopicData) -> list[LogicalBlock]:
        """工作视图超过折叠阈值时返回保留后缀之前的旧 blocks；未超过或无可折叠前缀时为空。"""
        engine = self._engine
        if topic.is_empty or not engine.should_fold(topic.total_tokens):
            return []
        # 保留块数以 Engine 配置为单一事实源。
        return engine.select_blocks_to_fold(topic.blocks, engine.config.fold_retain_recent_blocks)

    async def _fold_if_needed(self, belong_to: WorkspaceIdentity, topic_id: str) -> bool:
        """工作视图超过折叠阈值时写这一次的摘要并追加一条折叠记录，返回是否写下了。

        调用方持有该话题的 lease。写作者只看此前的折叠摘要，不改写它；写回在摘要返回之后一次
        完成，取消或失败时什么都不写。
        """
        topic = self._store.get(belong_to, topic_id)
        if topic is None:
            return False
        blocks_to_fold = self._blocks_to_fold(topic)
        if not blocks_to_fold:
            return False
        logger.info("工作视图超过折叠阈值，折叠: topic_id=%s", topic_id)
        summary = await self._fold_summary_writer.generate_summary(
            blocks_to_fold,
            first_turn_number=topic.folded_until + 1,
            earlier_summary=topic.fold_summary,
        )
        # lease 保证等待摘要期间交互记录与折叠记录没变，折叠前缀照样成立。
        written = self._store.append_fold(
            belong_to, topic_id, folded=blocks_to_fold, summary=summary
        )
        self._require_leased_topic(written, topic_id)
        return True

    # ========== 进展记录 ==========

    async def write_progress_entry(self, belong_to: WorkspaceIdentity, topic_id: str) -> bool:
        """写一条进展记录，返回是否写下了；触发规则见模块说明的触发表：写进展记录。

        生成失败时先记下失败的位置，再照常抛出，让这次维护以失败结束。没有写进展记录的模型时
        话题扫描不开始，这里直接返回。
        """
        writer = self._topic_writer
        if writer is None:
            return False
        topic = self._store.get(belong_to, topic_id)
        if topic is None:
            return False
        start = topic.recorded_until
        covered = topic.interactions[start:]
        if not covered:
            return False
        covered_until = topic.interaction_count
        # 这一条仍然覆盖 start 之后的全部交互；写它的材料里，已经被折叠的那几轮只有摘要。
        raw_start = max(start, topic.folded_until)
        try:
            text = await writer.write_progress_entry(
                topic.progress_record,
                topic.interactions[raw_start:],
                first_turn_number=raw_start + 1,
                folded_summaries=self._fold_summaries_after(topic, start),
            )
        except Exception:
            self._working_set.mark_progress_failed(belong_to, topic_id, covered_until)
            raise
        written = self._store.append_progress_entry(
            belong_to, topic_id, text=text, covered=covered, covered_until=covered_until
        )
        if written is None:
            logger.info(
                "话题在写进展记录期间离开了话题池，这一条不记: topic_id=%s, covered_until=%s",
                topic_id,
                covered_until,
            )
            return False
        logger.info(
            "写下一条进展记录: topic_id=%s, covered_turns=%s, covered_until=%s, chars=%s",
            topic_id,
            len(covered),
            covered_until,
            len(text),
        )
        return True

    # ========== 命名 ==========

    async def name_topic(self, belong_to: WorkspaceIdentity, topic_id: str) -> bool:
        """为话题命名，返回是否写下了；触发规则见模块说明的触发表：命名。

        只读开始时已经收到的轮次，写完才追加；话题已经命名、或命名期间离开了话题池时不写。没有
        命名的模型时不开始，这里直接返回。
        """
        writer = self._topic_writer
        if writer is None:
            return False
        topic = self._store.get(belong_to, topic_id)
        if topic is None or topic.named:
            return False
        title, summary = await writer.write_name(topic.interactions)
        written = self._store.append_named(belong_to, topic_id, title=title, summary=summary)
        if written is None:
            logger.info("话题在命名期间离开了话题池，命名不记: topic_id=%s", topic_id)
            return False
        logger.info(
            "话题已命名: topic_id=%s, interaction_count=%s", topic_id, topic.interaction_count
        )
        return True

    # ========== 话题的维护：折叠、写进展记录与命名的执行 ==========

    def _start_maintenance(
        self,
        belong_to: WorkspaceIdentity,
        topic_id: str,
        task: Literal["fold", "progress_entry", "naming"],
    ) -> bool:
        """开始一件话题维护，不等它结束；返回是否开始了。

        同一话题已有一件在做、或维护已关闭时不开始，留到下一次判断。开始时同步发出结局为
        ``started`` 的话题事件：接收交互时开始的维护，它的开始事件因此先于这一轮的结果发出。
        维护没有写下东西时不再发结局，只有这个开始事件，例如关闭时被取消，或维护期间话题离开了
        话题池。
        """
        key = (belong_to, topic_id)
        if self._maintenance_closed or key in self._maintenance:
            return False
        running = asyncio.create_task(
            self._run_maintenance(belong_to, topic_id, task), name=f"topic_{task}:{topic_id}"
        )
        self._maintenance[key] = running
        running.add_done_callback(lambda _done: self._maintenance.pop(key, None))
        event_type, _ = _MAINTENANCE_EVENTS[task]
        self._topic_events(belong_to, topic_id).emit(event_type, status="started")
        return True

    async def _run_maintenance(
        self,
        belong_to: WorkspaceIdentity,
        topic_id: str,
        task: Literal["fold", "progress_entry", "naming"],
    ) -> None:
        """执行一件话题维护，写下了就发出对应的话题事件；失败只记日志与事件，话题保持原样。

        取消（关闭维护时）照常传播，不发结局事件：维护只在模型返回之后才写回，取消时什么也没写。
        """
        event_type, failure_reason = _MAINTENANCE_EVENTS[task]
        started = time.monotonic()
        try:
            if task == "fold":
                written = await self.fold_topic(belong_to, topic_id)
            elif task == "progress_entry":
                written = await self.write_progress_entry(belong_to, topic_id)
            else:
                written = await self.name_topic(belong_to, topic_id)
        except Exception as error:
            logger.warning(
                "话题维护失败，话题保持原样: reason=%s, topic_id=%s",
                failure_reason,
                topic_id,
                exc_info=error,
            )
            self._topic_events(belong_to, topic_id).emit(
                event_type,
                status="failed",
                severity="warning",
                reason=failure_reason,
                data={"duration_ms": _elapsed_ms(started), "error_class": type(error).__name__},
            )
            return
        if written:
            self._topic_events(belong_to, topic_id).emit(
                event_type, status="completed", data={"duration_ms": _elapsed_ms(started)}
            )

    async def close_maintenance(self) -> None:
        """关闭话题维护：不再开始新的，进行中的取消并等它们结束；系统停止时在排空交互之前调用。"""
        self._maintenance_closed = True
        running = list(self._maintenance.values())
        for task in running:
            task.cancel()
        await asyncio.gather(*running, return_exceptions=True)

    # ========== 本话题生成的记忆与沉淀完成 ==========

    async def record_generated_memories(
        self,
        topic_id: str,
        *,
        belong_to: WorkspaceIdentity,
        generated: frozenset[str],
        absorbed_into: Mapping[str, str],
    ) -> None:
        """把一次生成执行后本话题新生成的记忆与合并改指记到话题上；不取 lease。

        退役话题的日志删除之前照样记：话题退役时可能还有排在前面的同话题沉淀，随退役执行的
        最后一次沉淀要认得它们写下的记忆。话题已被删除、或日志已经删除时不记。
        """
        self._store.append_generated_memories(
            belong_to, topic_id, generated=generated, absorbed_into=absorbed_into
        )

    async def get_generated_memories(
        self, topic_id: str, *, belong_to: WorkspaceIdentity
    ) -> frozenset[str] | None:
        """本话题生成的记忆，退役话题的日志删除之前同样交出；话题不存在时为 ``None``。"""
        return self._store.get_generated_memories(belong_to, topic_id)

    async def record_settled(
        self, topic_id: str, *, belong_to: WorkspaceIdentity, settled_until: int
    ) -> None:
        """记下一次沉淀到达终态；触发规则见模块说明的触发表：沉淀到达终态。

        ``settled_until`` 是这一次沉淀覆盖到的位置。追加之前先看话题是否还在池中：不在时是已经
        退役或已被删除；已被删除时 ``append_settled`` 找不到它、返回 ``None``，什么都不记。
        """
        self._working_set.clear_settling(belong_to, topic_id, settled_until=settled_until)
        retired = self._store.get(belong_to, topic_id) is None
        topic = self._store.append_settled(belong_to, topic_id, settled_until=settled_until)
        if topic is not None and retired and not topic.has_unsettled_interactions:
            self._store.delete(belong_to, topic_id)

    # ========== 退役与删除 ==========

    async def _retire_lru_for_new_topic(self, belong_to: WorkspaceIdentity) -> None:
        """池满时让最久没用的话题逐个退役；触发规则见模块说明的触发表：池满时为新话题腾位置。

        通常只退役一个；驻留容量在两次运行之间调小、读回的话题超出容量时，循环到池有空位为止。
        候选在选出之后才被占用、或已被别的操作移出池时，记下它、改选下一个。
        """
        attempted: set[str] = set()
        while self._working_set.needs_eviction(belong_to):
            lru_topic_id = self._working_set.select_lru_candidate(belong_to, exclude=attempted)
            if lru_topic_id is None:  # 池满但全部候选正被占用，无法安全退役
                raise TopicBusyError("话题池已满且全部话题正被占用，稍后重试")
            try:
                completed, _ = await self._settle_topic(
                    belong_to,
                    lru_topic_id,
                    reason=TriggerReason.LRU_EVICTION,
                    retire=True,
                    raise_on_admission_failure=True,
                )
            except TopicBusyError:  # 候选在选择后进入 busy，改选其他话题
                attempted.add(lru_topic_id)
                continue
            if not completed:  # 候选已被其他生命周期操作移除，重查容量后改选
                attempted.add(lru_topic_id)

    async def delete_topic(self, belong_to: WorkspaceIdentity, topic_id: str) -> TopicDeleteResult:
        """话题池的手动删除，返回是否删除；触发规则见模块说明的触发表：删除。"""
        lease = self._working_set.acquire(belong_to, topic_id)
        if lease is None:
            return TopicDeleteResult(topic_id=topic_id, removed=False)
        try:
            removed = self._store.delete(belong_to, topic_id)
            if removed:
                self._working_set.remove(belong_to, topic_id)
                self._topic_events(belong_to, topic_id).emit(RuntimeEventType.TOPIC_DELETED)
            return TopicDeleteResult(topic_id=topic_id, removed=removed)
        finally:
            self._working_set.release(lease)

    # ========== 扫描与启动时读回 ==========

    async def scan_topics_once(self) -> list[str]:
        """话题扫描，返回这一轮开始写进展记录、被沉淀或退役的话题；触发规则见模块说明的触发表：
        写进展记录、沉淀。

        每个没有被占用的驻留话题先看要不要写一条进展记录，再看要不要沉淀，两者都以
        ``_advance_reason`` 判断自己的位置是否该往前推。写进展记录作为话题的维护开始，扫描不等它
        写完。
        """
        touched: list[str] = []
        for belong_to, topic_id, idle_seconds in self._working_set.list_unleased():
            started = self._start_progress_entry_if_due(belong_to, topic_id, idle_seconds)
            settled = await self._settle_if_due(belong_to, topic_id, idle_seconds)
            if started or settled:
                touched.append(topic_id)
        return touched

    def _start_progress_entry_if_due(
        self, belong_to: WorkspaceIdentity, topic_id: str, idle_seconds: float
    ) -> bool:
        """话题扫描中写进展记录的一步，返回是否开始；触发规则见模块说明的触发表：写进展记录。"""
        if self._topic_writer is None:
            return False
        topic = self._store.get(belong_to, topic_id)
        if topic is None:
            return False
        if self._working_set.progress_failed_until(belong_to, topic_id) >= topic.interaction_count:
            return False
        reason = self._advance_reason(
            topic,
            topic.recorded_until,
            idle_seconds,
            after_seconds=self._config.progress_record_after_seconds,
            after_tokens=self._config.progress_record_after_tokens,
        )
        if reason is None:
            return False
        return self._start_maintenance(belong_to, topic_id, "progress_entry")

    async def _settle_if_due(
        self, belong_to: WorkspaceIdentity, topic_id: str, idle_seconds: float
    ) -> bool:
        """话题扫描中沉淀的一步，返回是否沉淀或退役；触发规则见模块说明的触发表：沉淀。"""
        topic = self._store.get(belong_to, topic_id)
        if topic is None or topic.is_empty:
            # 存储里已经没有的话题与从没接收过交互的空话题没有材料，只在停下够久时清掉陈旧的
            # 驻留记录或退役。
            if idle_seconds <= self._config.settle_after_seconds:
                return False
            reason: TriggerReason | None = TriggerReason.IDLE_TIMEOUT
        else:
            reason = self._advance_reason(
                topic,
                self._settled_or_settling_until(belong_to, topic),
                idle_seconds,
                after_seconds=self._config.settle_after_seconds,
                after_tokens=self._config.settle_after_tokens,
            )
        if reason is None:
            return False
        logger.debug("话题到了沉淀的时候: topic_id=%s, reason=%s", topic_id, reason.value)
        # 读取与 _settle_topic 取得 lease 之间没有 await，判断时的空话题在 lease 内仍为空。
        retire = topic is not None and topic.is_empty
        try:
            completed, _ = await self._settle_topic(
                belong_to,
                topic_id,
                reason=reason,
                retire=retire,
                raise_on_admission_failure=False,
            )
        except TopicBusyError:  # 列出候选之后才被占用，留给下一轮
            return False
        return completed

    def restore_topics(self, topics: Sequence[TopicData]) -> None:
        """为从日志读回的话题登记驻留；触发规则见模块说明的触发表：启动。

        在接收交互之前调用，驻留记录此时为空。按 ``last_update`` 从旧到新登记，最久没有写入的
        是第一个退役候选：访问时间不写进日志，最近写入的时间是上次运行访问顺序的近似。
        """
        for topic in sorted(topics, key=lambda topic: topic.last_update):
            self._working_set.touch(topic.workspace_identity, topic.topic_id)

    async def resettle_retired_topics(
        self, retired: Sequence[tuple[TopicData, TopicRetiredRecord]]
    ) -> int:
        """重新发起退役话题没有完成的最后一次沉淀，返回发起的数量；触发规则见模块说明的触发表：
        启动。

        在生成队列启动之后调用。材料由日志组装，带着原来的退役原因；生成队列没有为它建任务时
        直接经 :meth:`record_settled` 记下，日志随之删除。
        """
        resubmitted = 0
        for topic, retired_record in retired:
            belong_to = topic.workspace_identity
            material = TopicSettleMaterial.from_topic_data(
                topic,
                belong_to=belong_to,
                reason=retired_record.reason,
                retires_topic=True,
                settled_until=topic.settled_until,
            )
            assert material is not None  # 读回时只交来还有未沉淀交互的话题
            try:
                generation_task = await self._bus.request(
                    PatchouliLocalRoutes.GENERATION_SUBMIT_SETTLEMENT, material
                )
            except (WorkQueueCapacityError, WorkQueueStoppedError):
                logger.warning(
                    "退役话题的最后一次沉淀没有被接纳，日志保留到下次启动: "
                    "reason=topic_resettle_rejected, topic_id=%s",
                    topic.topic_id,
                    exc_info=True,
                )
                continue
            if generation_task is None:
                await self.record_settled(
                    topic.topic_id, belong_to=belong_to, settled_until=len(material.interactions)
                )
            resubmitted += 1
        return resubmitted

    # ========== 内部实现 ==========

    async def _ensure_topic(
        self,
        belong_to: WorkspaceIdentity,
        target_topic_id: str,
        *,
        created_by: Literal["interaction", "prepare"],
        user_message: str,
    ) -> str:
        """确保目标话题存在并返回真实 topic_id，接收交互与为写入预先确定话题共用。

        目标是已有话题时它必须在池中，不在时抛出 :class:`ResourceNotFoundError`；目标为
        ``NEW_TOPIC`` 时池满先让最久没用的话题退役，再建立话题并登记驻留，标题与摘要见模块说明的
        “新话题的标题与摘要”。``created_by`` 只用于新建话题的事件。
        """
        if target_topic_id != "NEW_TOPIC":
            if self._store.get(belong_to, target_topic_id) is None:
                raise ResourceNotFoundError(
                    details={"resource": "topic", "topic_id": target_topic_id}
                )
            return target_topic_id
        await self._retire_lru_for_new_topic(belong_to)
        topic = self._store.create(
            belong_to, topic_summary=topic_excerpt(" ".join(user_message.split()))
        )
        # 创建即入池：避免 Store 有记录而 WorkingSet 不可见的孤儿窗口。
        self._working_set.touch(belong_to, topic.topic_id)
        self._topic_events(belong_to, topic.topic_id).emit(
            RuntimeEventType.TOPIC_CREATED, data={"created_by": created_by}
        )
        return topic.topic_id

    def _settled_or_settling_until(self, belong_to: WorkspaceIdentity, topic: TopicData) -> int:
        """已经完成与仍在途的沉淀中较远的那个覆盖到第几轮：在途的只记在进程内，话题的读取值只有
        已经完成的。按量判断与冻结材料都从这里算起，刚按量沉淀过的一段因此不会再沉淀一次。
        """
        return max(topic.settled_until, self._working_set.settling_until(belong_to, topic.topic_id))

    @classmethod
    def _advance_reason(
        cls,
        topic: TopicData,
        position: int,
        idle_seconds: float,
        *,
        after_seconds: float,
        after_tokens: int,
    ) -> TriggerReason | None:
        """写进展记录与沉淀共用的规则：第 ``position`` 轮之后有交互，并且话题停下超过
        ``after_seconds``，或这些交互积了超过 ``after_tokens``，这个位置就该往前推。

        停下够久时返回 ``IDLE_TIMEOUT``，同时积够了也一样；只是积够了时返回 ``VOLUME_THRESHOLD``；
        不该推时返回 ``None``。写进展记录只看是不是 ``None``，沉淀把它记作这次沉淀的原因。
        """
        if position >= topic.interaction_count:
            return None
        if idle_seconds > after_seconds:
            return TriggerReason.IDLE_TIMEOUT
        if cls._tokens_after(topic, position) > after_tokens:
            return TriggerReason.VOLUME_THRESHOLD
        return None

    @staticmethod
    def _tokens_after(topic: TopicData, position: int) -> int:
        """第 ``position`` 轮之后各轮的 token 估算之和；按各轮写入时的估算，已经折叠的轮次也算。"""
        return sum(block.total_tokens for block in topic.interactions[position:])

    @staticmethod
    def _fold_summaries_after(topic: TopicData, position: int) -> list[str]:
        """覆盖第 ``position`` 轮之后的折叠记录的摘要，按折叠顺序。

        跨过 ``position`` 的一条整条给出：摘要不能按轮切开。更早的折叠记录覆盖的轮次已经写进
        此前的进展记录，不再给；旧版本的累积摘要读回之后，它之前各条的摘要为空串，同样不给。
        """
        summaries: list[str] = []
        fold_end = 0
        for fold in topic.folds:
            fold_end += len(fold.folded_block_ids)
            if fold_end > position and fold.summary:
                summaries.append(fold.summary)
        return summaries

    @staticmethod
    def _require_leased_topic(written: TopicData | None, topic_id: str) -> None:
        """持有 lease 时的写入必须找到话题，找不到时以“目标话题不存在”失败。

        话题只在持有 lease 时删除或退役，持有期间不会离开；但排队等 lease 的期间，前一个持有者
        可能已经让它退役或删除了它，这时写入找不到话题。
        """
        if written is None:
            raise ResourceNotFoundError(details={"resource": "topic", "topic_id": topic_id})

    def _topic_events(self, belong_to: WorkspaceIdentity, topic_id: str) -> RuntimeEventPublisher:
        return self._events.bind(topic_id=topic_id, workspace_id=belong_to.workspace_id)

    def _emit_topic_settled(
        self,
        belong_to: WorkspaceIdentity,
        topic_id: str,
        reason: TriggerReason,
        *,
        generation_submitted: bool,
        retired: bool,
    ) -> None:
        """发出 ``topic.settled``：沉淀被生成队列接纳，或话题没有新交互直接退役。

        在接纳时发出，不等沉淀到达终态；它与日志中沉淀到达终态时写下的 ``settled`` 记录不是
        同一件事，``settled_until`` 只由后者推进。``retired`` 表示话题是否随之离开话题池，没有
        新交互的退役不提交生成。
        """
        self._topic_events(belong_to, topic_id).emit(
            RuntimeEventType.TOPIC_SETTLED,
            data={
                "reason": reason.value,
                "generation_submitted": generation_submitted,
                "retired": retired,
            },
        )


__all__ = ["PerceptionFamiliar"]
