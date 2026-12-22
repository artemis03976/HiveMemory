from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

from hivememory.core.errors import ResourceNotFoundError, ResourceUnavailableError
from hivememory.core.models import (
    IdentityScope,
    ProgressEntry,
    TopicInteraction,
    TopicLastTurn,
    TopicListItem,
    TopicOverview,
    TopicReading,
    TopicReadTarget,
    TopicRecentInteractions,
    TopicTurnExcerpt,
    TurnEvent,
    WorkspaceIdentity,
    final_assistant_message,
    require_identity_scope,
    topic_excerpt,
    turn_reply_text,
)
from hivememory.core.models.topic import UNRECORDED_TURN_EXCERPTS
from hivememory.patchouli.contracts.local_routes import (
    PatchouliLocalRoutes,
    read_topic_interactions,
)
from hivememory.patchouli.contracts.topic_management import (
    TopicDeleteResult,
    TopicDetail,
    TopicSettleResult,
)

if TYPE_CHECKING:
    from hivememory.patchouli.runtime.bus import PatchouliBus

logger = logging.getLogger(__name__)

# 打开话题时取最近几轮：足以辨认手上的工作，又不一次推给读者大段历史。
OPEN_RECENT_TURNS = 3
# 浏览时一次至多取回的轮数：常用的相邻浏览一次读完，也不为展示开头而加载数千轮。
HISTORY_READ_MAX_TURNS = 32
# 短期读取的这两种拒绝表示这个实例此刻没有可读的进展，话题自身的资料照常交付；其余拒绝与故障照常传出。
_SHORT_TERM_ABSENT = frozenset({"short_term_disabled", "short_term_storage_unavailable"})


class TopicManagementService:
    """Patchouli 对外提供的 Topic 管理应用服务。

    管理列表与生命周期变更由 workspace root API 授权；进程读取话题
    时由系统以 root 授权。本层是授权点以下的资源 owner，只接收授权点组装的
    ``IdentityScope``，不接收工作 actor。Topic 可见性仍由领域实现强制。

    ``prepare_topic`` 为一轮确认或建立话题，由 root API 为任务进程的写入与
    Import Bus 的写入时确定话题调用，不属于 Actor 行为目录。

    各项读取先查话题概况，再按概况中的末轮位置一次读出所需原文，结果以取得概况时为准：两次
    请求之间话题换出、改名或追加了新轮次，也保留第一次的成员、顺序、标题与位置；原文只追加，
    按固定位置读到的正是概况所说的那几轮。第二次请求失败时整次读取失败，不交回缺了原文的结果。
    """

    def __init__(self, *, bus: PatchouliBus) -> None:
        # Topic public API 只通过 local bus 组合 topic primitives，不直接持有 familiar。
        self._bus = bus

    async def list_active_topics(
        self,
        *,
        identity_scope: IdentityScope,
        include_empty: bool = False,
    ) -> tuple[TopicListItem, ...]:
        """话题池中的话题，最近访问的在前；``include_empty`` 为假时略去还没收到交互的话题。

        每个话题至多读末轮与末条进展：各话题的末轮一次读完，末条经短期记忆逐个话题取得，取材量与
        历史进展的条数无关。短期记忆停用或短期库没有打开时条数与末条为空值；末条越过概况中的末轮时，
        这个话题的进展这一次同样为空值并记下诊断。不读其他历史，不改变话题池。
        """
        workspace = require_identity_scope(identity_scope).workspace_identity
        pooled, _ = await self._bus.request(
            PatchouliLocalRoutes.TOPIC_LIST_OVERVIEWS, "pool", belong_to=workspace
        )
        listed = [o for o in pooled if include_empty or o.interaction_count > 0]
        last_turns = {
            turn.topic_id: turn
            for turn in await self._read(
                tuple(
                    (o.topic.topic_id, o.interaction_count, o.interaction_count)
                    for o in listed
                    if o.interaction_count > 0
                ),
                workspace,
            )
        }
        items = []
        for overview in listed:
            latest = _within_overview(
                await self._progress_entries(overview.topic.topic_id, workspace, first_entry=-1),
                overview,
            )
            items.append(
                TopicListItem(
                    overview=overview,
                    last_turn_excerpt=(
                        _turn_excerpt(last_turns[overview.topic.topic_id])
                        if overview.interaction_count > 0
                        else None
                    ),
                    progress_count=(
                        None if latest is None else (latest[-1].entry_number if latest else 0)
                    ),
                    latest_progress=latest[-1].text if latest else None,
                )
            )
        return tuple(items)

    async def get_topic_detail(
        self, *, identity_scope: IdentityScope, topic_id: str
    ) -> TopicDetail:
        """按标识读取单个话题的详情，话题池外的同样可读；不存在或不属于 scope 时 ``ResourceNotFoundError``。

        1. 取概况，以其中的轮数 ``T`` 为准。
        2. 经短期记忆取全部进展。短期停用或短期库没有打开时进展为空值；末条越过 ``T`` 时这一次也不交付
           进展并记下诊断：要么是概况之后新的一轮已经写成进展，要么是短期库与话题时间线分别从备份恢复，
           不能把未来的轮次算进来，也不能把负数改成 0。
        3. 一次回读第 ``T`` 轮与进展还没有覆盖的最近至多 3 轮，重叠只取一次。

        不算访问，不换入话题，不触发加工。
        """
        workspace = require_identity_scope(identity_scope).workspace_identity
        found, _ = await self._bus.request(
            PatchouliLocalRoutes.TOPIC_LIST_OVERVIEWS,
            "by_ids",
            belong_to=workspace,
            topic_ids=(topic_id,),
        )
        if not found or found[0].topic.workspace_identity != workspace:
            raise ResourceNotFoundError(details={"resource": "topic", "topic_id": topic_id})
        overview = found[0]
        count = overview.interaction_count
        entries = _within_overview(await self._progress_entries(topic_id, workspace), overview)
        covered = None if entries is None else (entries[-1].last_position if entries else 0)
        first = count
        if covered is not None and covered < count:
            first = max(covered + 1, count - UNRECORDED_TURN_EXCERPTS + 1)
        turns = await self._read(((topic_id, first, count),), workspace) if count > 0 else ()
        last = turns[-1] if turns else None
        return TopicDetail(
            overview=overview,
            last_turn=None if last is None else _last_turn(last),
            model_used=None if last is None else last.interaction.model_used or None,
            progress_entries=entries,
            unrecorded_turns=(
                None
                if covered is None
                else tuple(_turn_excerpt(turn) for turn in turns if turn.position > covered)
            ),
        )

    async def get_topic_data(
        self,
        *,
        identity_scope: IdentityScope,
        topic_id: str,
        recent_limit: int,
    ) -> TopicRecentInteractions | None:
        """无副作用读取调用方可见的话题元信息与最近至多 ``recent_limit`` 轮交互。

        话题池外的话题同样可读；话题不在时为空。空话题或上限不为正时只交回元信息，不读原文。
        """
        workspace = require_identity_scope(identity_scope).workspace_identity
        found, _ = await self._bus.request(
            PatchouliLocalRoutes.TOPIC_LIST_OVERVIEWS,
            "by_ids",
            belong_to=workspace,
            topic_ids=(topic_id,),
        )
        if not found or found[0].topic.workspace_identity != workspace:
            # 控制面同样隐藏越域资源，不能把下游异常结果升级为可见性泄漏。
            return None
        topic, count = found[0].topic, found[0].interaction_count
        if count == 0 or recent_limit <= 0:
            return TopicRecentInteractions(topic=topic)
        first = max(1, count - recent_limit + 1)
        turns = await self._read(((topic_id, first, count),), workspace)
        return TopicRecentInteractions(topic=topic, interactions=turns)

    async def read_history(
        self,
        *,
        identity_scope: IdentityScope,
        target: TopicReadTarget,
    ) -> TopicReading | None:
        """按读取目标无副作用地取话题历史；话题池外的话题同样可读，话题不在时为空。

        打开时取最近 ``OPEN_RECENT_TURNS`` 轮，空话题只交回概况。浏览与读原文时先按概况核对整个
        范围，末轮超出当时的轮数就只交回概况、不读原文；范围合法时从首轮起至多取
        ``HISTORY_READ_MAX_TURNS`` 轮，读者仍可以指定任意长的范围，这个上限只约束一次取多少。只读
        一个事件时取所在的一轮，按原序号选出事件与下一个事件的序号；这一轮中没有这个序号时只交回概况。
        """
        workspace = require_identity_scope(identity_scope).workspace_identity
        found, _ = await self._bus.request(
            PatchouliLocalRoutes.TOPIC_LIST_OVERVIEWS,
            "by_ids",
            belong_to=workspace,
            topic_ids=(target.topic_id,),
        )
        if not found or found[0].topic.workspace_identity != workspace:
            return None
        overview = found[0]
        span = _history_span(target, overview.interaction_count)
        if span is None:
            return TopicReading(target=target, overview=overview)
        first, last = span
        turns = await self._read(((target.topic_id, first, last),), workspace)
        if target.event is None:
            return TopicReading(target=target, overview=overview, interactions=turns)
        return _select_event(target, overview, turns[0].interaction.turn_events)

    async def topic_of_interaction(
        self,
        *,
        identity_scope: IdentityScope,
        interaction_id: str,
    ) -> str | None:
        """收下这一轮交互的话题标识，只在目标 Workspace 的话题中找。"""
        scope = require_identity_scope(identity_scope)
        return await self._bus.request(
            PatchouliLocalRoutes.TOPIC_OF_INTERACTION,
            interaction_id,
            belong_to=scope.workspace_identity,
        )

    async def settle_and_retire_topic(
        self,
        *,
        identity_scope: IdentityScope,
        topic_id: str,
    ) -> TopicSettleResult:
        """通过本地总线沉淀并退役话题（生命周期变更授权在能力层），返回稳定业务结果。"""
        scope = require_identity_scope(identity_scope)
        return await self._bus.request(
            PatchouliLocalRoutes.TOPIC_SETTLE_AND_RETIRE,
            scope.workspace_identity,
            topic_id,
        )

    async def delete_topic(
        self,
        *,
        identity_scope: IdentityScope,
        topic_id: str,
    ) -> TopicDeleteResult:
        """通过本地总线删除话题（生命周期变更授权在能力层），不沉淀。"""
        scope = require_identity_scope(identity_scope)
        return await self._bus.request(
            PatchouliLocalRoutes.TOPIC_DELETE,
            scope.workspace_identity,
            topic_id,
        )

    async def prepare_topic(
        self,
        *,
        identity_scope: IdentityScope,
        interaction_id: str,
        target_topic_id: str,
        user_message: str,
    ) -> str:
        """为一轮确认或建立话题，返回真实话题标识；这一轮已有归属时沿用，不再按选择确认。

        ``target_topic_id`` 为已有话题时确认它存在，换出不影响确认；为 ``NEW_TOPIC``
        时建立新话题，``user_message`` 是这一轮的用户消息，作为新话题的初始请求。
        归属取 scope 的 Workspace。
        """
        scope = require_identity_scope(identity_scope)
        return await self._bus.request(
            PatchouliLocalRoutes.TOPIC_PREPARE,
            interaction_id,
            target_topic_id,
            user_message,
            scope.workspace_identity,
        )

    async def _progress_entries(
        self, topic_id: str, workspace: WorkspaceIdentity, *, first_entry: int | None = None
    ) -> tuple[ProgressEntry, ...] | None:
        """话题从 ``first_entry`` 起已写成的进展，省略时为全部；短期记忆停用或短期库没有打开时为
        ``None``。"""
        try:
            return await self._bus.request(
                PatchouliLocalRoutes.SHORT_TERM_READ_ENTRIES,
                topic_id,
                belong_to=workspace,
                first_entry=first_entry,
            )
        except ResourceUnavailableError as error:
            if (
                error.details.get("resource") == "short_term"
                and error.details.get("reason") in _SHORT_TERM_ABSENT
            ):
                return None
            raise

    async def _read(
        self, ranges: tuple[tuple[str, int, int], ...], workspace: WorkspaceIdentity
    ) -> tuple[TopicInteraction, ...]:
        """一次读出各段原文；没有要读的段时不发请求。"""
        if not ranges:
            return ()
        return await read_topic_interactions(self._bus, ranges, belong_to=workspace)


def _history_span(target: TopicReadTarget, count: int) -> tuple[int, int] | None:
    """这次读取要取回的首末轮；打开空话题，或浏览的末轮超出话题当时的轮数时为空，不读原文。"""
    if target.mode == "open":
        return (max(1, count - OPEN_RECENT_TURNS + 1), count) if count else None
    assert target.first is not None and target.last is not None
    if target.last > count:
        return None
    return target.first, min(target.last, target.first + HISTORY_READ_MAX_TURNS - 1)


def _select_event(
    target: TopicReadTarget, overview: TopicOverview, events: Sequence[TurnEvent]
) -> TopicReading:
    """一轮中原序号为目标事件的那个事件，与它之后的下一个事件的序号；序号不靠加一推算。"""
    for index, event in enumerate(events):
        if event.sequence == target.event:
            following = events[index + 1].sequence if index + 1 < len(events) else None
            return TopicReading(target=target, overview=overview, event=event, next_event=following)
    return TopicReading(target=target, overview=overview)


def _within_overview(
    entries: tuple[ProgressEntry, ...] | None, overview: TopicOverview
) -> tuple[ProgressEntry, ...] | None:
    """进展不越过概况中的末轮时原样交回，越过时交回 ``None`` 并记下诊断。

    越过的来源有两种：概况之后新的一轮已经写成进展，或短期库与话题时间线分别从备份恢复。两种都不能把
    概况之外的轮次算进来，也不能截短一条进展或把未整理的轮数改成 0。
    """
    if not entries or entries[-1].last_position <= overview.interaction_count:
        return entries
    topic = overview.topic
    logger.warning(
        "进展越过话题时间线的末轮，这一次不交付进展: reason=progress_beyond_timeline, "
        "workspace_id=%s, topic_id=%s, interaction_count=%s, last_position=%s",
        topic.workspace_identity.workspace_id,
        topic.topic_id,
        overview.interaction_count,
        entries[-1].last_position,
    )
    return None


def _user_message(turn: TopicInteraction) -> str:
    """一轮的用户消息；后台唤醒引发的一轮没有用户消息，这时为空。"""
    return next(
        (event.content for event in turn.interaction.turn_events if event.kind == "user_message"),
        "",
    )


def _last_turn(turn: TopicInteraction) -> TopicLastTurn:
    """末轮的完整展示：用户消息，与这一轮按顺序拼接的全部助手正文。"""
    return TopicLastTurn(
        user=_user_message(turn), assistant=turn_reply_text(turn.interaction.turn_events)
    )


def _turn_excerpt(turn: TopicInteraction) -> TopicTurnExcerpt:
    """一轮的节选：用户消息与最后一条助手消息，各截到固定长度。"""
    return TopicTurnExcerpt(
        turn_number=turn.position,
        user=topic_excerpt(_user_message(turn)),
        assistant=topic_excerpt(final_assistant_message(turn.interaction.turn_events)),
    )


__all__ = ["TopicManagementService"]
