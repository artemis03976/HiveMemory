"""PerceptionFamiliar 感知链路集成测试（lease 编排架构）。

真实协作：PerceptionFamiliar + MemoryPerceptionEngine + TopicWorkingSet
+ ShortTermMemoryStore（话题日志写在临时目录）；折叠摘要的写作者与
Bus（Generation 队列）是边界之外协作者，使用 Mock，时间使用可控时钟。

测试覆盖:
- 新话题的标题与摘要：接收交互与为写入预先确定话题都以“新建话题”与这一轮的用户消息建立
- receive_interaction: 新建/指定话题写入、binding 幂等、话题正被占着时
  排队等且等待不计入时限、等待期间话题离开话题池时按目标不存在失败、未知目标
- 池满时为新话题腾位置: 最久没用的话题退役、busy 候选改选、接纳失败传播
- 折叠: 写入之后开始折叠、这一轮不等它；折叠追加只有这一次摘要的折叠记录且不移除交互记录、
  折叠摘要按顺序拼接、失败后话题完整且可再次折叠、话题正被占着时排队等、话题已退役时直接结束、
  未超保留块数不折叠
- settle_and_retire_topic / delete_topic 具名用例，含 admission 失败可重试、已沉淀的话题退役不生成
- 话题扫描中的沉淀：话题停下够久时只沉淀，话题留在话题池、访问时间不变，没有新交互不再沉淀；
  从没接收过交互的空话题停下够久时直接退役；从不停下的话题积够了还没沉淀的交互时按量沉淀、留在
  池中，在途的那一段不再计入，空话题不因按量退役；两个维度同时成立时记为停下；折叠后沉淀携带
  被折叠的轮次
- 沉淀进度在生成完成时推进：接纳后只记在途，在途期间不重复沉淀同一段，完成后日志记下进度；
  协调器没有建任务时立即记下
- 退役与删除：退役话题的日志保留到最后一次沉淀完成再删除，其间照样记下与交出本话题生成的记忆；
  没有未完成沉淀的退役与手动删除立即删除日志
- 本话题生成的记忆不取 lease：折叠等待摘要、沉淀等待接纳期间记下的生成的记忆在写回之后仍在
- 进展记录：话题停下超过阈值、或还没整理的交互积累超过阈值时扫描开始写一条，写一条只看旧进展
  记录与还没整理的交互（其中已经被折叠的只给覆盖它们的折叠记录的摘要），写下之后两个维度都从这一条
  之后算，没有新交互不再开始；失败后同一位置不重试，有新交互后再写；写一条不取 lease，生成期间
  话题退役时这一条不记；两件事都到了时，同一次话题扫描既开始写一条、又沉淀
- 话题的维护：交互不等写进展记录；同一话题同时至多一件；写下与失败各发出话题事件，失败只记日志与
  事件、话题不变；关闭维护取消进行中的、之后不再开始；写入之后判断折叠出错时这一轮仍然写入成功
- 命名：第一轮交互应用之后命名一次，之后不再命名；失败不写、发出失败的事件，下一轮交互应用之后再
  做；交互不等命名；命名期间话题退役时不记；关闭维护时取消进行中的命名
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio

from hivememory.components.events.bus import RecordingRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.components.work_queue import WorkQueueCapacityError, WorkQueueStoppedError
from hivememory.config.patchouli import GenerationTranscriptConfig, PerceptionEngineConfig
from hivememory.core.errors import ModelProviderError, ResourceNotFoundError
from hivememory.core.models import WorkspaceAssetRef, system_actor_for_workspace
from hivememory.core.protocol.models import InteractionPayload
from hivememory.engines.perception.fold_summary import RuleFoldSummaryWriter
from hivememory.engines.perception.memory_perception_engine import MemoryPerceptionEngine
from hivememory.engines.perception.models import TriggerReason
from hivememory.engines.perception.topic_writer import TopicWriter
from hivememory.memory_library.adapters.short_term import JsonlShortTermStorage
from hivememory.memory_library.stores import ShortTermMemoryStore
from hivememory.patchouli.contracts.errors import TopicBusyError, TopicSettleAdmissionError
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.control.memory_generation.models import (
    MemoryGenerationSource,
    MemoryGenerationTask,
)
from hivememory.patchouli.services.perception import PerceptionFamiliar
from hivememory.patchouli.services.topic_working_set import TopicWorkingSet
from tests.helpers.llm import DEFAULT_LLM_PARAMS, CallbackLLMService, ScriptedLLMService
from tests.helpers.sessions import make_interaction_payload
from tests.helpers.workspace import make_identity_scope


def _identity_scope(user_id="u1", agent_id="a1"):
    return make_identity_scope(user_id=user_id, agent_id=agent_id)


def _payload(message: str = "hello", answer: str | None = None) -> InteractionPayload:
    return make_interaction_payload(message, answer if answer is not None else f"answer:{message}")


def _generation_task(task_id="task-1", topic_id="t1") -> MemoryGenerationTask:
    return MemoryGenerationTask(
        task_id=task_id,
        topic_id=topic_id,
        label=topic_id,
        source=MemoryGenerationSource.SETTLE,
        belong_to=_identity_scope().workspace_identity,
        from_actor=_identity_scope().actor_identity,
    )


def _accept_settlement_task(route, payload):
    """在 generation 边界返回确定性的已接纳任务快照。"""
    return MemoryGenerationTask(
        task_id=f"memtask-{payload.topic_id}",
        topic_id=payload.topic_id,
        label=payload.topic_id,
        source=MemoryGenerationSource.SETTLE,
        belong_to=payload.belong_to,
        from_actor=system_actor_for_workspace(payload.belong_to),
    )


def _folding_writer() -> Mock:
    """这一次的摘要写明从第几轮起折叠了几块，以及收到的此前摘要，便于断言折叠记录只存这一次。"""
    writer = Mock()
    writer.generate_summary = AsyncMock(
        side_effect=lambda blocks_to_fold, *, first_turn_number, earlier_summary: (
            f"turn {first_turn_number}+{len(blocks_to_fold)} after [{earlier_summary}]"
        )
    )
    return writer


class _FakeClock:
    """可控单调时钟：由测试手动推进，替代真实时间。"""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _make_familiar(
    tmp_path,
    *,
    max_resident=5,
    settle_after=30,
    engine_config=None,
    summary_writer=None,
    bus=None,
    clock=None,
    events: RecordingRuntimeEventSink | None = None,
    progress_record_after=30,
    progress_record_after_tokens=999999,
    settle_after_tokens=999999,
    writer_llm=None,
    apply_timeout_seconds=30.0,
):
    """构造 (familiar, store, working_set, bus) 测试组合。

    Engine、写进展记录与命名的 TopicWriter、Store、WorkingSet 与日志为真实对象；折叠摘要的
    写作者与模型是边界外的替身，没有给出 ``writer_llm`` 时不写进展记录、也不命名；时间使用可控
    时钟。给出 ``writer_llm`` 时，还没有命名的话题收到交互之后也会命名，只测写进展记录的测试因此
    从已经命名的话题开始（``_named_topic``）。
    按量的两个阈值缺省足够大，只看停下多久的测试不受它们影响。
    """
    clock = clock or _FakeClock()
    store = ShortTermMemoryStore(JsonlShortTermStorage(tmp_path / "topics"))
    working_set = TopicWorkingSet(max_resident=max_resident, clock=clock)
    if summary_writer is None:
        summary_writer = Mock()
        summary_writer.generate_summary = AsyncMock(return_value="test summary")
    bus = bus or Mock()
    bus.request = AsyncMock(return_value=None)
    topic_writer = None
    if writer_llm is not None:
        topic_writer = TopicWriter(
            writer_llm,
            DEFAULT_LLM_PARAMS,
            timeout_seconds=60,
            transcript_config=GenerationTranscriptConfig(),
        )
    familiar = PerceptionFamiliar(
        engine=MemoryPerceptionEngine(
            config=engine_config or PerceptionEngineConfig(fold_token_threshold=999999)
        ),
        fold_summary_writer=summary_writer,
        topic_writer=topic_writer,
        store=store,
        working_set=working_set,
        bus=bus,
        config=SimpleNamespace(
            settle_after_seconds=settle_after,
            progress_record_after_seconds=progress_record_after,
            settle_after_tokens=settle_after_tokens,
            progress_record_after_tokens=progress_record_after_tokens,
        ),
        runtime_events=RuntimeEventPublisher(events) if events is not None else None,
        apply_timeout_seconds=apply_timeout_seconds,
    )
    _FAMILIARS.append(familiar)
    return familiar, store, working_set, bus


# 本测试建立的感知；写入或扫描开始的维护在测试结束时关闭，不留到下一个测试。
_FAMILIARS: list[PerceptionFamiliar] = []


@pytest_asyncio.fixture(autouse=True)
async def _close_topic_maintenance():
    yield
    while _FAMILIARS:
        await _FAMILIARS.pop().close_maintenance()


async def _wait_until(condition, timeout: float = 2.0) -> None:
    """有界地等后台的维护做完：条件成立即返回，超时则失败。"""
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.01)


def _append_to_topic(store, working_set, scope, topic_id: str, *messages: str) -> None:
    """不经过感知、直接把几轮写进话题并登记驻留：只测折叠、沉淀或写进展记录本身时，写入不会顺带
    开始一次折叠。"""
    engine = MemoryPerceptionEngine(config=PerceptionEngineConfig())
    for message in messages:
        payload = _payload(message)
        store.append_interaction(
            scope.workspace_identity,
            topic_id,
            block=engine.build_block(payload, scope.actor_identity),
            interaction_id=f"i-{topic_id}-{message}",
            model_used=payload.model_used,
        )
    working_set.touch(scope.workspace_identity, topic_id)


def _named_topic(store, belong_to, topic_id: str) -> None:
    """建立一个已经命名的话题：它收到交互之后不再命名，只测写进展记录或折叠时用它。"""
    store.create(belong_to, topic_id=topic_id)
    store.append_named(belong_to, topic_id, title="发布", summary="讨论发布流程")


def _log_exists(tmp_path, topic_id: str) -> bool:
    return (tmp_path / "topics" / f"{topic_id}.jsonl").exists()


def _topic_events(events: RecordingRuntimeEventSink) -> list[tuple[str, str | None, dict]]:
    """话题事件的类型、话题与 data，按发出顺序。"""
    return [
        (event.event_type, event.topic_id, event.data)
        for event in events.events
        if event.event_type.startswith("topic.")
    ]


# ========== receive_interaction：接收一轮交互 ==========


class TestApplyInteraction:
    @pytest.mark.asyncio
    async def test_new_topic_creates_topic_and_tracks_residency(self, tmp_path):
        familiar, store, working_set, bus = _make_familiar(tmp_path)
        scope = _identity_scope()

        topic_id = await familiar.receive_interaction(
            _payload(),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            interaction_id="i-1",
        )

        topic = store.get(scope.workspace_identity, topic_id)
        assert topic is not None
        assert topic.block_count == 1
        assert topic.topic_title == "新建话题"
        # 驻留工作集记录了话题
        assert working_set.select_lru_candidate(scope.workspace_identity) == topic_id

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("message", "summary"),
        [
            ("部署\n  贪吃蛇游戏", "部署 贪吃蛇游戏"),
            ("长" * 250, "长" * 200 + "(已截断)"),
            ("", ""),
        ],
    )
    async def test_new_topic_is_summarized_by_the_turns_user_message(
        self, tmp_path, message, summary
    ):
        """新话题的标题是“新建话题”，摘要是这一轮的用户消息，压成一行、截到 200 字；用户消息
        为空时摘要为空。"""
        familiar, store, _, _ = _make_familiar(tmp_path)
        scope = _identity_scope()

        topic_id = await familiar.receive_interaction(
            _payload(message),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            interaction_id="i-new",
        )

        topic = store.get(scope.workspace_identity, topic_id)
        assert (topic.topic_title, topic.topic_summary) == ("新建话题", summary)

    @pytest.mark.asyncio
    async def test_prepared_new_topic_is_summarized_by_the_given_user_message(self, tmp_path):
        """为写入预先建立的话题同样以“新建话题”与交来的这一轮用户消息建立，那时还没有交互。"""
        familiar, store, _, _ = _make_familiar(tmp_path)
        workspace = _identity_scope().workspace_identity

        topic_id = await familiar.prepare_topic("NEW_TOPIC", "部署\n  贪吃蛇游戏", workspace)

        topic = store.get(workspace, topic_id)
        assert (topic.topic_title, topic.topic_summary) == ("新建话题", "部署 贪吃蛇游戏")

    @pytest.mark.asyncio
    async def test_existing_topic_appends_blocks_and_dedupes_bindings(self, tmp_path):
        familiar, store, _, _ = _make_familiar(tmp_path)
        scope = _identity_scope()
        store.create(scope.workspace_identity, topic_id="t-fixed", topic_title="Fixed")
        ref = WorkspaceAssetRef(token="token-1", asset_id="asset-1")

        first = await familiar.receive_interaction(
            _payload("a"),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            target_topic_id="t-fixed",
            interaction_id="i-1",
            asset_refs=(ref,),
        )
        second = await familiar.receive_interaction(
            _payload("b"),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            target_topic_id="t-fixed",
            interaction_id="i-2",
            asset_refs=(WorkspaceAssetRef(token="token-1", asset_id="asset-1"),),
        )

        assert first == second == "t-fixed"
        topic = store.get(scope.workspace_identity, "t-fixed")
        assert topic.block_count == 2
        # 同一资产重复使用只保留首次交互事实
        assert len(topic.bindings) == 1
        assert topic.bindings[0].first_bound_interaction_id == "i-1"

    @pytest.mark.asyncio
    async def test_interaction_waits_for_a_held_topic_beyond_the_time_limit(self, tmp_path):
        """话题正被占着时这一轮排队等，等待不计入时限：放开之后照常写入，不报正忙、也不超时。"""
        familiar, store, working_set, _ = _make_familiar(tmp_path, apply_timeout_seconds=0.01)
        scope = _identity_scope()
        workspace = scope.workspace_identity
        store.create(workspace, topic_id="t1")
        lease = working_set.acquire(workspace, "t1")

        receiving = asyncio.create_task(
            familiar.receive_interaction(
                _payload(),
                belong_to=workspace,
                from_actor=scope.actor_identity,
                target_topic_id="t1",
            )
        )
        finished_while_held, _ = await asyncio.wait({receiving}, timeout=0.05)
        written_while_held = store.get(workspace, "t1").block_count
        working_set.release(lease)
        topic_id = await asyncio.wait_for(receiving, timeout=1)

        assert (finished_while_held, written_while_held) == (set(), 0)
        assert topic_id == "t1"
        assert store.get(workspace, "t1").block_count == 1

    @pytest.mark.asyncio
    async def test_topic_leaving_the_pool_while_waiting_fails_as_unknown_target(self, tmp_path):
        """排队等的期间，占着话题的一方删除了它：这一轮以目标不存在失败，不把话题写回。"""
        familiar, store, working_set, _ = _make_familiar(tmp_path)
        scope = _identity_scope()
        workspace = scope.workspace_identity
        store.create(workspace, topic_id="t1")
        lease = working_set.acquire(workspace, "t1")
        receiving = asyncio.create_task(
            familiar.receive_interaction(
                _payload(),
                belong_to=workspace,
                from_actor=scope.actor_identity,
                target_topic_id="t1",
            )
        )
        await asyncio.sleep(0)

        store.delete(workspace, "t1")
        working_set.release(lease)

        with pytest.raises(ResourceNotFoundError):
            await asyncio.wait_for(receiving, timeout=1)
        assert store.get(workspace, "t1") is None

    @pytest.mark.asyncio
    async def test_unknown_target_is_rejected(self, tmp_path):
        familiar, _, _, _ = _make_familiar(tmp_path)

        with pytest.raises(ResourceNotFoundError):
            await familiar.receive_interaction(
                _payload(),
                belong_to=_identity_scope().workspace_identity,
                from_actor=_identity_scope().actor_identity,
                target_topic_id="missing",
            )


# ========== LRU 驱逐 ==========


class TestLruRetirement:
    @pytest.mark.asyncio
    async def test_pool_full_retires_least_recently_used_topic(self, tmp_path):
        clock = _FakeClock()
        familiar, store, _, bus = _make_familiar(tmp_path, max_resident=2, clock=clock)
        scope = _identity_scope()
        t1 = await familiar.receive_interaction(
            _payload("1"), belong_to=scope.workspace_identity, from_actor=scope.actor_identity
        )
        clock.advance(10)
        t2 = await familiar.receive_interaction(
            _payload("2"), belong_to=scope.workspace_identity, from_actor=scope.actor_identity
        )
        clock.advance(10)

        t3 = await familiar.receive_interaction(
            _payload("3"), belong_to=scope.workspace_identity, from_actor=scope.actor_identity
        )

        assert store.get(scope.workspace_identity, t1) is None  # 最久未访问被驱逐
        assert store.get(scope.workspace_identity, t2) is not None
        assert store.get(scope.workspace_identity, t3) is not None
        # 驱逐走统一 settle 时序并向 Generation 提交材料
        assert bus.request.await_args.args[0] == PatchouliLocalRoutes.GENERATION_SUBMIT_SETTLEMENT
        task = bus.request.await_args.args[1]
        assert task.topic_id == t1
        assert task.reason is TriggerReason.LRU_EVICTION
        assert task.retires_topic is True

    @pytest.mark.asyncio
    async def test_busy_candidate_is_skipped_for_older_leased_topic(self, tmp_path):
        clock = _FakeClock()
        familiar, store, working_set, _ = _make_familiar(tmp_path, max_resident=2, clock=clock)
        scope = _identity_scope()
        t1 = await familiar.receive_interaction(
            _payload("1"), belong_to=scope.workspace_identity, from_actor=scope.actor_identity
        )
        clock.advance(10)
        t2 = await familiar.receive_interaction(
            _payload("2"), belong_to=scope.workspace_identity, from_actor=scope.actor_identity
        )
        clock.advance(10)
        lease = working_set.acquire(scope.workspace_identity, t1)
        assert lease is not None

        t3 = await familiar.receive_interaction(
            _payload("3"), belong_to=scope.workspace_identity, from_actor=scope.actor_identity
        )

        # t1 被占用跳过，改选 t2 驱逐
        assert store.get(scope.workspace_identity, t1) is not None
        assert store.get(scope.workspace_identity, t2) is None
        assert store.get(scope.workspace_identity, t3) is not None
        working_set.release(lease)

    @pytest.mark.asyncio
    async def test_admission_failure_preserves_topic_and_propagates(self, tmp_path):
        familiar, store, _, bus = _make_familiar(tmp_path, max_resident=1)
        scope = _identity_scope()
        t1 = await familiar.receive_interaction(
            _payload("1"), belong_to=scope.workspace_identity, from_actor=scope.actor_identity
        )
        bus.request = AsyncMock(side_effect=RuntimeError("admission boom"))

        with pytest.raises(RuntimeError, match="admission boom"):
            await familiar.receive_interaction(
                _payload("2"), belong_to=scope.workspace_identity, from_actor=scope.actor_identity
            )

        # admission 失败：话题内容完整保留，可重试
        assert store.get(scope.workspace_identity, t1) is not None
        assert store.get(scope.workspace_identity, t1).block_count == 1

    @pytest.mark.asyncio
    async def test_pool_full_with_all_candidates_busy_raises(self, tmp_path):
        familiar, _, working_set, _ = _make_familiar(tmp_path, max_resident=1)
        scope = _identity_scope()
        t1 = await familiar.receive_interaction(
            _payload("1"), belong_to=scope.workspace_identity, from_actor=scope.actor_identity
        )
        working_set.acquire(scope.workspace_identity, t1)  # 唯一候选正被占用

        with pytest.raises(TopicBusyError, match="全部话题正被占用"):
            await familiar.receive_interaction(
                _payload("2"), belong_to=scope.workspace_identity, from_actor=scope.actor_identity
            )


# ========== 折叠 ==========


# 每轮写入后都折叠时，写入第三轮之后的折叠摘要：前两轮各有一条折叠记录，按顺序拼接。
FOLDED_TWICE = "turn 1+1 after []\n\nturn 2+1 after [turn 1+1 after []]"


def _fold_every_block_config() -> PerceptionEngineConfig:
    """每个 block 都超过阈值、只保留最近 1 块：第二块写入后即有可折叠前缀。"""
    return PerceptionEngineConfig(fold_token_threshold=1, fold_retain_recent_blocks=1)


async def _apply_to_topic(familiar, scope, topic_id: str, *messages: str) -> None:
    for message in messages:
        await familiar.receive_interaction(
            _payload(message),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            target_topic_id=topic_id,
            interaction_id=f"i-{topic_id}-{message}",
        )


# 按量触发的测试用的阈值：``_medium_turn`` 的一轮连同回复约 107 token，一轮没超过，两轮超过。
_VOLUME_TOKENS = 150


def _medium_turn(letter: str) -> str:
    """约 100 token 的一条用户消息；不同的字母给出不同的交互 id。"""
    return letter * 200


class TestFold:
    @pytest.mark.asyncio
    async def test_receive_starts_a_fold_after_the_write_without_waiting_for_it(self, tmp_path):
        """写入之后工作视图超过折叠阈值时开始一次折叠：这一轮先返回，折叠随后写回。"""
        summarizing = asyncio.Event()
        release = asyncio.Event()

        async def summarize(blocks_to_fold, **_context):
            summarizing.set()
            await release.wait()
            return "summary"

        writer = Mock()
        writer.generate_summary = AsyncMock(side_effect=summarize)
        familiar, store, _, _ = _make_familiar(
            tmp_path, engine_config=_fold_every_block_config(), summary_writer=writer
        )
        scope = _identity_scope()
        workspace = scope.workspace_identity
        store.create(workspace, topic_id="t1")

        await asyncio.wait_for(_apply_to_topic(familiar, scope, "t1", "a", "b"), timeout=1)
        await asyncio.wait_for(summarizing.wait(), timeout=1)
        blocks_while_folding = [block.user_message for block in store.get(workspace, "t1").blocks]
        release.set()
        await _wait_until(lambda: store.get(workspace, "t1").fold_summary == "summary")

        assert blocks_while_folding == ["a", "b"]
        assert [block.user_message for block in store.get(workspace, "t1").blocks] == ["b"]

    @pytest.mark.asyncio
    async def test_fold_topic_appends_fold_records_and_keeps_interactions(self, tmp_path):
        """折叠只推进工作视图：交互记录不移除，每次折叠追加一条只有这一次摘要的记录；写作者收到
        被折叠的第一轮的轮次号，此前的摘要只作上下文、不被改写，折叠摘要按顺序拼接。"""
        familiar, store, working_set, bus = _make_familiar(
            tmp_path, engine_config=_fold_every_block_config(), summary_writer=_folding_writer()
        )
        scope = _identity_scope()
        store.create(scope.workspace_identity, topic_id="t1")

        for message in ("a", "b", "c"):
            _append_to_topic(store, working_set, scope, "t1", message)
            await familiar.fold_topic(scope.workspace_identity, "t1")

        topic = store.get(scope.workspace_identity, "t1")
        first, second, third = topic.interactions
        assert [block.user_message for block in topic.interactions] == ["a", "b", "c"]
        assert [fold.folded_block_ids for fold in topic.folds] == [
            (first.block_id,),
            (second.block_id,),
        ]
        assert [block.user_message for block in topic.blocks] == ["c"]
        assert [fold.summary for fold in topic.folds] == [
            "turn 1+1 after []",
            "turn 2+1 after [turn 1+1 after []]",
        ]
        assert topic.fold_summary == FOLDED_TWICE
        assert topic.total_tokens == third.total_tokens
        assert familiar.needs_fold(scope.workspace_identity, "t1") is False
        # 折叠只压缩上下文，不触发记忆生成，也不驱逐话题
        bus.request.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_writes_recorded_while_summarizing_survive_the_fold(self, tmp_path):
        """记下生成的记忆不取 lease：折叠等待摘要期间记下的，折叠写回之后仍在话题上。"""
        summarizing = asyncio.Event()
        release = asyncio.Event()

        async def summarize(blocks_to_fold, **_context):
            summarizing.set()
            await release.wait()
            return "summary"

        writer = Mock()
        writer.generate_summary = AsyncMock(side_effect=summarize)
        familiar, store, working_set, _ = _make_familiar(
            tmp_path, engine_config=_fold_every_block_config(), summary_writer=writer
        )
        scope = _identity_scope()
        workspace = scope.workspace_identity
        store.create(workspace, topic_id="t1")
        _append_to_topic(store, working_set, scope, "t1", "a", "b")

        folding = asyncio.create_task(familiar.fold_topic(workspace, "t1"))
        await asyncio.wait_for(summarizing.wait(), timeout=1)
        await familiar.record_generated_memories(
            "t1", belong_to=workspace, generated=frozenset({"m"}), absorbed_into={}
        )
        release.set()
        await folding

        topic = store.get(workspace, "t1")
        assert (topic.fold_summary, topic.topic_generated_memory_ids) == ("summary", {"m"})

    @pytest.mark.asyncio
    async def test_failed_fold_leaves_topic_intact_and_can_fold_again(self, tmp_path):
        """摘要失败时话题原样保留并释放占用，之后的折叠照常完成。"""
        writer = Mock()
        writer.generate_summary = AsyncMock(
            side_effect=[RuntimeError("summary writer down"), "folded-summary"]
        )
        familiar, store, working_set, _ = _make_familiar(
            tmp_path, engine_config=_fold_every_block_config(), summary_writer=writer
        )
        scope = _identity_scope()
        store.create(scope.workspace_identity, topic_id="t1")
        _append_to_topic(store, working_set, scope, "t1", "a", "b")
        before = store.get(scope.workspace_identity, "t1")

        with pytest.raises(RuntimeError, match="summary writer down"):
            await familiar.fold_topic(scope.workspace_identity, "t1")

        assert store.get(scope.workspace_identity, "t1") == before
        await familiar.fold_topic(scope.workspace_identity, "t1")
        topic = store.get(scope.workspace_identity, "t1")
        assert [block.user_message for block in topic.blocks] == ["b"]
        assert topic.fold_summary == "folded-summary"

    @pytest.mark.asyncio
    async def test_fold_waits_for_the_topic_held_by_another_use_case(self, tmp_path):
        """话题正被占着（例如沉淀中）时折叠排队等，占用放开之后照常折叠。"""
        familiar, store, working_set, _ = _make_familiar(
            tmp_path, engine_config=_fold_every_block_config(), summary_writer=_folding_writer()
        )
        scope = _identity_scope()
        workspace = scope.workspace_identity
        store.create(workspace, topic_id="t1")
        _append_to_topic(store, working_set, scope, "t1", "a", "b")
        lease = working_set.acquire(workspace, "t1")

        folding = asyncio.create_task(familiar.fold_topic(workspace, "t1"))
        await asyncio.sleep(0)
        folded_while_held = store.get(workspace, "t1").fold_summary
        working_set.release(lease)

        assert await asyncio.wait_for(folding, timeout=1) is True
        assert folded_while_held == ""
        assert store.get(workspace, "t1").fold_summary == "turn 1+1 after []"

    @pytest.mark.asyncio
    async def test_fold_topic_ends_without_reviving_retired_topic(self, tmp_path):
        """折叠开始前话题已被沉淀并退役：直接结束，不把话题写回。"""
        familiar, store, working_set, bus = _make_familiar(
            tmp_path, engine_config=_fold_every_block_config(), summary_writer=_folding_writer()
        )
        scope = _identity_scope()
        store.create(scope.workspace_identity, topic_id="t1")
        _append_to_topic(store, working_set, scope, "t1", "a", "b")
        bus.request.side_effect = _accept_settlement_task
        await familiar.settle_and_retire_topic(scope.workspace_identity, "t1")

        assert await familiar.fold_topic(scope.workspace_identity, "t1") is False

        assert store.get(scope.workspace_identity, "t1") is None
        assert familiar.needs_fold(scope.workspace_identity, "t1") is False

    @pytest.mark.asyncio
    async def test_blocks_within_retain_count_need_no_fold(self, tmp_path):
        """超过阈值但块数不多于保留数时没有可折叠前缀：不需要折叠，折叠也不改动话题。"""
        familiar, store, _, _ = _make_familiar(
            tmp_path,
            engine_config=PerceptionEngineConfig(
                fold_token_threshold=1, fold_retain_recent_blocks=5
            ),
        )
        scope = _identity_scope()
        topic_id = await familiar.receive_interaction(
            _payload("q", "a"),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            target_topic_id="NEW_TOPIC",
        )

        assert familiar.needs_fold(scope.workspace_identity, topic_id) is False
        await familiar.fold_topic(scope.workspace_identity, topic_id)
        data = store.get(scope.workspace_identity, topic_id)
        assert data.fold_summary == ""
        assert len(data.blocks) == 1


# ========== manual_settle / evict 具名用例 ==========


class TestNamedUseCases:
    @pytest.mark.asyncio
    async def test_settle_and_retire_admits_task_then_retires_topic(self, tmp_path):
        events = RecordingRuntimeEventSink()
        familiar, store, _, bus = _make_familiar(tmp_path, events=events)
        scope = _identity_scope()
        topic_id = await familiar.receive_interaction(
            _payload(),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            interaction_id="i-1",
        )
        accepted = _generation_task("task-1", topic_id)
        bus.request = AsyncMock(return_value=accepted)

        result = await familiar.settle_and_retire_topic(scope.workspace_identity, topic_id)

        assert result.topic_id == topic_id
        assert result.generation_task_id == "task-1"
        assert result.generation_submitted is True
        assert store.get(scope.workspace_identity, topic_id) is None
        route, task = bus.request.await_args.args
        assert route == PatchouliLocalRoutes.GENERATION_SUBMIT_SETTLEMENT
        assert task.retires_topic is True
        assert _topic_events(events) == [
            ("topic.created", topic_id, {"created_by": "interaction"}),
            (
                "topic.settled",
                topic_id,
                {
                    "reason": TriggerReason.MANUAL_SETTLE.value,
                    "generation_submitted": True,
                    "retired": True,
                },
            ),
        ]

    @pytest.mark.asyncio
    async def test_settle_and_retire_retires_settled_topic_without_generation(self, tmp_path):
        """停下后已沉淀完成、之后没有新交互的话题，手动沉淀并退役时直接退役，不再生成，日志立即删除。"""
        events = RecordingRuntimeEventSink()
        clock = _FakeClock()
        familiar, store, _, bus = _make_familiar(
            tmp_path, settle_after=30, clock=clock, events=events
        )
        scope = _identity_scope()
        topic_id = await familiar.receive_interaction(
            _payload(),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            interaction_id="i-1",
        )
        clock.advance(100)
        assert await familiar.scan_topics_once() == [topic_id]

        result = await familiar.settle_and_retire_topic(scope.workspace_identity, topic_id)

        assert result.generation_submitted is False
        assert result.generation_task_id is None
        assert bus.request.await_count == 1  # 只有停下后的那次沉淀
        assert store.get(scope.workspace_identity, topic_id) is None
        assert not _log_exists(tmp_path, topic_id)  # 沉淀都已完成，日志随退役删除
        assert _topic_events(events)[-1] == (
            "topic.settled",
            topic_id,
            {
                "reason": TriggerReason.MANUAL_SETTLE.value,
                "generation_submitted": False,
                "retired": True,
            },
        )

    @pytest.mark.asyncio
    async def test_settle_and_retire_busy_topic_raises_busy_error(self, tmp_path):
        familiar, store, working_set, _ = _make_familiar(tmp_path)
        scope = _identity_scope()
        topic_id = await familiar.receive_interaction(
            _payload(),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            interaction_id="i-1",
        )
        working_set.acquire(scope.workspace_identity, topic_id)

        with pytest.raises(TopicBusyError):
            await familiar.settle_and_retire_topic(scope.workspace_identity, topic_id)

        assert store.get(scope.workspace_identity, topic_id) is not None

    @pytest.mark.asyncio
    async def test_settle_and_retire_unknown_topic_raises_not_found(self, tmp_path):
        familiar, _, _, _ = _make_familiar(tmp_path)

        with pytest.raises(ResourceNotFoundError):
            await familiar.settle_and_retire_topic(_identity_scope().workspace_identity, "missing")

    @pytest.mark.asyncio
    async def test_delete_topic_removes_topic_and_log_without_settling(self, tmp_path):
        events = RecordingRuntimeEventSink()
        familiar, store, working_set, bus = _make_familiar(tmp_path, events=events)
        scope = _identity_scope()
        topic_id = await familiar.receive_interaction(
            _payload(),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            interaction_id="i-1",
        )

        result = await familiar.delete_topic(scope.workspace_identity, topic_id)

        await familiar.record_settled(topic_id, belong_to=scope.workspace_identity, settled_until=1)

        assert result.removed is True
        assert store.get(scope.workspace_identity, topic_id) is None
        assert working_set.select_lru_candidate(scope.workspace_identity) is None
        assert not _log_exists(tmp_path, topic_id)  # 之后到达的沉淀完成没有日志可记
        bus.request.assert_not_awaited()  # 删除不沉淀
        assert [event_type for event_type, _, _ in _topic_events(events)] == [
            "topic.created",
            "topic.deleted",
        ]

    @pytest.mark.asyncio
    async def test_delete_busy_topic_reports_not_removed(self, tmp_path):
        familiar, store, working_set, _ = _make_familiar(tmp_path)
        scope = _identity_scope()
        topic_id = await familiar.receive_interaction(
            _payload(),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            interaction_id="i-1",
        )
        working_set.acquire(scope.workspace_identity, topic_id)

        result = await familiar.delete_topic(scope.workspace_identity, topic_id)

        assert result.removed is False
        assert store.get(scope.workspace_identity, topic_id) is not None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "failure", [WorkQueueCapacityError("memory", 1), WorkQueueStoppedError("stopped")]
    )
    async def test_settle_and_retire_admission_failure_keeps_topic_intact_and_allows_retry(
        self, tmp_path, failure
    ):
        events = RecordingRuntimeEventSink()
        familiar, store, _, bus = _make_familiar(tmp_path, events=events)
        scope = _identity_scope()
        topic_id = await familiar.receive_interaction(
            _payload("question", "answer"),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            target_topic_id="NEW_TOPIC",
        )
        before = store.get(scope.workspace_identity, topic_id)
        bus.request = AsyncMock(side_effect=failure)

        with pytest.raises(TopicSettleAdmissionError, match="可重试"):
            await familiar.settle_and_retire_topic(scope.workspace_identity, topic_id)

        after = store.get(scope.workspace_identity, topic_id)
        assert after is not None
        assert [b.user_message for b in after.blocks] == [b.user_message for b in before.blocks]
        assert after.fold_summary == before.fold_summary
        assert "topic.settled" not in [event_type for event_type, _, _ in _topic_events(events)]

        # 修复 admission 后可再次重试并成功结束生命周期
        bus.request = AsyncMock(return_value=None)
        result = await familiar.settle_and_retire_topic(scope.workspace_identity, topic_id)
        assert result.topic_id == topic_id
        assert store.get(scope.workspace_identity, topic_id) is None


# ========== 话题扫描 ==========


class TestMaintenance:
    @pytest.mark.asyncio
    async def test_scan_for_settle_settles_timed_out_topic_and_keeps_it_in_pool(self, tmp_path):
        """停下后沉淀，话题仍在存储与驻留中，访问时间不变；协调器没有建任务时没有可等的完成，
        立即记下覆盖到的交互数。"""
        events = RecordingRuntimeEventSink()
        clock = _FakeClock()
        familiar, store, working_set, bus = _make_familiar(
            tmp_path, settle_after=30, clock=clock, events=events
        )
        scope = _identity_scope()
        stale_id = await familiar.receive_interaction(
            _payload("1"),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            interaction_id="i-1",
        )
        clock.advance(100)
        fresh_id = await familiar.receive_interaction(
            _payload("2"),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            interaction_id="i-2",
        )

        flushed = await familiar.scan_topics_once()

        assert flushed == [stale_id]
        assert store.get(scope.workspace_identity, stale_id).settled_until == 1
        assert store.get(scope.workspace_identity, fresh_id).settled_until == 0
        # 访问时间没有被沉淀刷新：话题仍在驻留集合中，停下的时长照旧。
        assert working_set.list_unleased() == [
            (scope.workspace_identity, stale_id, 100),
            (scope.workspace_identity, fresh_id, 0),
        ]
        route, settlement = bus.request.await_args.args
        assert route == PatchouliLocalRoutes.GENERATION_SUBMIT_SETTLEMENT
        assert settlement.reason == TriggerReason.IDLE_TIMEOUT
        assert settlement.retires_topic is False
        assert _topic_events(events)[-1] == (
            "topic.settled",
            stale_id,
            {
                "reason": TriggerReason.IDLE_TIMEOUT.value,
                "generation_submitted": True,
                "retired": False,
            },
        )

    @pytest.mark.asyncio
    async def test_writes_recorded_while_awaiting_admission_survive_the_settlement(self, tmp_path):
        """沉淀等待生成队列接纳期间记下的生成的记忆，接纳之后仍在话题上。"""
        clock = _FakeClock()
        familiar, store, _, bus = _make_familiar(tmp_path, settle_after=30, clock=clock)
        scope = _identity_scope()
        workspace = scope.workspace_identity
        topic_id = await familiar.receive_interaction(
            _payload("1"),
            belong_to=workspace,
            from_actor=scope.actor_identity,
            interaction_id="i-1",
        )
        admitting = asyncio.Event()
        release = asyncio.Event()

        async def admit(route, payload):
            admitting.set()
            await release.wait()
            return _accept_settlement_task(route, payload)

        bus.request = AsyncMock(side_effect=admit)
        clock.advance(100)

        scan = asyncio.create_task(familiar.scan_topics_once())
        await asyncio.wait_for(admitting.wait(), timeout=1)
        await familiar.record_generated_memories(
            topic_id, belong_to=workspace, generated=frozenset({"m"}), absorbed_into={}
        )
        release.set()

        assert await scan == [topic_id]
        assert store.get(workspace, topic_id).topic_generated_memory_ids == {"m"}

    @pytest.mark.asyncio
    async def test_scan_for_settle_skips_leased_topic(self, tmp_path):
        clock = _FakeClock()
        familiar, store, working_set, _ = _make_familiar(tmp_path, settle_after=30, clock=clock)
        scope = _identity_scope()
        topic_id = await familiar.receive_interaction(
            _payload(),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            interaction_id="i-1",
        )
        clock.advance(100)
        working_set.acquire(scope.workspace_identity, topic_id)

        flushed = await familiar.scan_topics_once()

        assert flushed == []
        assert store.get(scope.workspace_identity, topic_id) is not None

    @pytest.mark.asyncio
    async def test_scan_for_settle_admission_failure_skips_and_preserves(self, tmp_path):
        clock = _FakeClock()
        familiar, store, _, bus = _make_familiar(tmp_path, settle_after=30, clock=clock)
        scope = _identity_scope()
        topic_id = await familiar.receive_interaction(
            _payload(),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            interaction_id="i-1",
        )
        clock.advance(100)
        bus.request = AsyncMock(side_effect=RuntimeError("admission boom"))

        flushed = await familiar.scan_topics_once()

        # 话题扫描不向上传播；话题与沉淀进度不变，下一轮重试
        assert flushed == []
        assert store.get(scope.workspace_identity, topic_id).has_unsettled_interactions is True
        bus.request = AsyncMock(return_value=None)
        assert await familiar.scan_topics_once() == [topic_id]

    @pytest.mark.asyncio
    async def test_scan_for_settle_settles_again_only_after_new_interactions(self, tmp_path):
        """话题停下的同一段时间里不重复沉淀；接收新交互后再次停下够久，沉淀覆盖到最新一轮。"""
        clock = _FakeClock()
        familiar, store, _, bus = _make_familiar(tmp_path, settle_after=30, clock=clock)
        scope = _identity_scope()
        topic_id = await familiar.receive_interaction(
            _payload("1"),
            belong_to=scope.workspace_identity,
            from_actor=scope.actor_identity,
            interaction_id="i-1",
        )
        clock.advance(100)
        assert await familiar.scan_topics_once() == [topic_id]

        clock.advance(100)
        assert await familiar.scan_topics_once() == []
        assert bus.request.await_count == 1

        await _apply_to_topic(familiar, scope, topic_id, "2")
        clock.advance(100)
        assert await familiar.scan_topics_once() == [topic_id]

        assert bus.request.await_count == 2
        settlement = bus.request.await_args.args[1]
        assert [block.user_message for block in settlement.interactions] == ["1", "2"]
        assert store.get(scope.workspace_identity, topic_id).settled_until == 2

    @pytest.mark.asyncio
    async def test_scan_for_settle_retires_empty_topic_without_generation(self, tmp_path):
        """为写入预先建立、从没接收过交互的空话题，停下够久时直接退役，不生成。"""
        events = RecordingRuntimeEventSink()
        clock = _FakeClock()
        familiar, store, working_set, bus = _make_familiar(
            tmp_path, settle_after=30, clock=clock, events=events
        )
        scope = _identity_scope()
        topic_id = await familiar.prepare_topic("NEW_TOPIC", "", scope.workspace_identity)

        clock.advance(100)
        flushed = await familiar.scan_topics_once()

        assert flushed == [topic_id]
        bus.request.assert_not_awaited()
        assert store.get(scope.workspace_identity, topic_id) is None
        assert working_set.select_lru_candidate(scope.workspace_identity) is None
        assert not _log_exists(tmp_path, topic_id)
        assert _topic_events(events)[-1] == (
            "topic.settled",
            topic_id,
            {
                "reason": TriggerReason.IDLE_TIMEOUT.value,
                "generation_submitted": False,
                "retired": True,
            },
        )

    @pytest.mark.asyncio
    async def test_active_topic_settles_by_volume_and_stays_in_pool(self, tmp_path):
        """从不停下的话题，还没沉淀的交互积累超过阈值时按量沉淀，话题留在池中；在途的沉淀覆盖的
        那一段不再计入，之后的交互没积够时不再沉淀。从没接收过交互的空话题不因按量退役。"""
        events = RecordingRuntimeEventSink()
        familiar, store, working_set, bus = _make_familiar(
            tmp_path, settle_after_tokens=_VOLUME_TOKENS, events=events
        )
        bus.request.side_effect = _accept_settlement_task
        scope = _identity_scope()
        workspace = scope.workspace_identity
        empty_id = await familiar.prepare_topic("NEW_TOPIC", "", workspace)
        store.create(workspace, topic_id="t1")

        await _apply_to_topic(familiar, scope, "t1", _medium_turn("a"))
        below = await familiar.scan_topics_once()
        await _apply_to_topic(familiar, scope, "t1", _medium_turn("b"))
        over = await familiar.scan_topics_once()
        await _apply_to_topic(familiar, scope, "t1", _medium_turn("c"))
        after_in_flight = await familiar.scan_topics_once()

        assert (below, over, after_in_flight) == ([], ["t1"], [])
        settlement = bus.request.await_args.args[1]
        assert (settlement.reason, settlement.retires_topic) == (
            TriggerReason.VOLUME_THRESHOLD,
            False,
        )
        assert {topic_id for _, topic_id, _ in working_set.list_unleased()} == {empty_id, "t1"}
        assert _topic_events(events)[-1] == (
            "topic.settled",
            "t1",
            {
                "reason": TriggerReason.VOLUME_THRESHOLD.value,
                "generation_submitted": True,
                "retired": False,
            },
        )

    @pytest.mark.asyncio
    async def test_topic_both_stopped_and_piled_up_settles_as_stopped(self, tmp_path):
        """停下够久与还没沉淀的交互积够了同时成立时，触发原因记为停下。"""
        clock = _FakeClock()
        familiar, store, _, bus = _make_familiar(
            tmp_path, settle_after=30, settle_after_tokens=_VOLUME_TOKENS, clock=clock
        )
        scope = _identity_scope()
        store.create(scope.workspace_identity, topic_id="t1")
        await _apply_to_topic(familiar, scope, "t1", _medium_turn("a"), _medium_turn("b"))
        clock.advance(100)

        assert await familiar.scan_topics_once() == ["t1"]
        assert bus.request.await_args.args[1].reason == TriggerReason.IDLE_TIMEOUT

    @pytest.mark.asyncio
    async def test_settle_scan_after_folding_carries_folded_turns_with_working_view(self, tmp_path):
        """折叠过的话题沉淀时，任务携带全部交互与折叠记录，生成材料仍是工作视图。"""
        clock = _FakeClock()
        familiar, store, working_set, bus = _make_familiar(
            tmp_path,
            settle_after=30,
            clock=clock,
            max_resident=2,
            engine_config=PerceptionEngineConfig(
                fold_token_threshold=10, fold_retain_recent_blocks=1
            ),
            summary_writer=_folding_writer(),
        )
        scope = _identity_scope(user_id="u-fold", agent_id="a-fold")
        workspace = scope.workspace_identity
        topic_id = "t-fold"
        store.create(workspace, topic_id=topic_id)

        for i in range(3):
            _append_to_topic(store, working_set, scope, topic_id, f"question-{i}-" * 80)
            await familiar.fold_topic(workspace, topic_id)

        folded = store.get(workspace, topic_id)
        assert folded.fold_summary == FOLDED_TWICE
        assert [block.user_message for block in folded.blocks] == ["question-2-" * 80]
        assert bus.request.await_count == 0
        bus.request.side_effect = _accept_settlement_task
        clock.advance(100)

        assert await familiar.scan_topics_once() == [topic_id]

        bus.request.assert_awaited_once()
        route, settlement = bus.request.await_args.args
        assert route == PatchouliLocalRoutes.GENERATION_SUBMIT_SETTLEMENT
        assert [block.user_message for block in settlement.interactions] == [
            f"question-{i}-" * 80 for i in range(3)
        ]
        assert len(settlement.folds) == 2
        assert settlement.fold_summary == FOLDED_TWICE
        assert [block.user_message for block in settlement.blocks] == ["question-2-" * 80]


# ========== 沉淀进度与退役话题的日志 ==========


class TestSettlementProgress:
    @pytest.mark.asyncio
    async def test_accepted_settlement_stays_in_flight_until_generation_completes(self, tmp_path):
        """接纳之后只记在途：日志中的进度不动，在途期间话题扫描不再沉淀同一段；生成完成后日志
        记下进度、在途清除，此后接收新交互的话题再次停下够久时照常沉淀。"""
        clock = _FakeClock()
        familiar, store, _, bus = _make_familiar(tmp_path, settle_after=30, clock=clock)
        bus.request.side_effect = _accept_settlement_task
        scope = _identity_scope()
        workspace = scope.workspace_identity
        topic_id = await familiar.receive_interaction(
            _payload("1"), belong_to=workspace, from_actor=scope.actor_identity
        )
        clock.advance(100)
        assert await familiar.scan_topics_once() == [topic_id]
        in_flight = store.get(workspace, topic_id)
        clock.advance(100)
        assert await familiar.scan_topics_once() == []

        await familiar.record_settled(topic_id, belong_to=workspace, settled_until=1)
        reloaded = ShortTermMemoryStore(JsonlShortTermStorage(tmp_path / "topics"))
        reloaded.load()
        await _apply_to_topic(familiar, scope, topic_id, "2")
        clock.advance(100)

        assert in_flight.settled_until == 0
        assert reloaded.get(workspace, topic_id).settled_until == 1
        assert await familiar.scan_topics_once() == [topic_id]
        assert bus.request.await_count == 2

    @pytest.mark.asyncio
    async def test_retired_topic_keeps_its_log_until_the_last_settlement_completes(self, tmp_path):
        """退役随沉淀被接纳时话题离开话题池，日志保留，排在前面的沉淀生成的记忆照样记、照样
        读；这次沉淀完成时记下进度并删除日志。"""
        familiar, store, _, bus = _make_familiar(tmp_path)
        bus.request.side_effect = _accept_settlement_task
        scope = _identity_scope()
        workspace = scope.workspace_identity
        topic_id = await familiar.receive_interaction(
            _payload("1"), belong_to=workspace, from_actor=scope.actor_identity
        )

        await familiar.settle_and_retire_topic(workspace, topic_id)
        await familiar.record_generated_memories(
            topic_id, belong_to=workspace, generated=frozenset({"m"}), absorbed_into={}
        )
        generated_while_retired = await familiar.get_generated_memories(
            topic_id, belong_to=workspace
        )
        kept = _log_exists(tmp_path, topic_id)
        await familiar.record_settled(topic_id, belong_to=workspace, settled_until=1)

        assert (store.get(workspace, topic_id), kept) == (None, True)
        assert generated_while_retired == {"m"}
        assert not _log_exists(tmp_path, topic_id)
        assert await familiar.get_generated_memories(topic_id, belong_to=workspace) is None

    @pytest.mark.asyncio
    async def test_retiring_while_a_settlement_is_in_flight_waits_for_it(self, tmp_path):
        """在途的沉淀已经覆盖全部交互时退役不再生成，日志保留到这次在途的沉淀完成。"""
        clock = _FakeClock()
        familiar, store, _, bus = _make_familiar(tmp_path, settle_after=30, clock=clock)
        bus.request.side_effect = _accept_settlement_task
        scope = _identity_scope()
        workspace = scope.workspace_identity
        topic_id = await familiar.receive_interaction(
            _payload("1"), belong_to=workspace, from_actor=scope.actor_identity
        )
        clock.advance(100)
        await familiar.scan_topics_once()

        result = await familiar.settle_and_retire_topic(workspace, topic_id)
        kept = _log_exists(tmp_path, topic_id)
        await familiar.record_settled(topic_id, belong_to=workspace, settled_until=1)

        assert (result.generation_submitted, bus.request.await_count) == (False, 1)
        assert (store.get(workspace, topic_id), kept) == (None, True)
        assert not _log_exists(tmp_path, topic_id)


# ========== 进展记录 ==========


class TestProgressRecord:
    @pytest.mark.asyncio
    async def test_stopped_topic_gets_entries_over_its_unrecorded_turns(self, tmp_path):
        """停下够久且有还没整理的交互时扫描开始写一条；写一条只看旧进展记录与还没整理的交互，写下
        之后没有新交互就不再开始。没停下够久的话题与空话题不开始。"""
        clock = _FakeClock()
        llm = ScriptedLLMService('{"entry": "讨论了发布顺序"}', '{"entry": "定下先发 staging"}')
        familiar, store, _, _ = _make_familiar(
            tmp_path, clock=clock, settle_after=999999, progress_record_after=30, writer_llm=llm
        )
        scope = _identity_scope()
        belong_to = scope.workspace_identity

        async def apply(message, topic_id):
            return await familiar.receive_interaction(
                _payload(message),
                belong_to=belong_to,
                from_actor=scope.actor_identity,
                target_topic_id=topic_id,
                interaction_id=f"i-{message}",
            )

        def entries():
            return store.get(belong_to, stopped).progress_record

        _named_topic(store, belong_to, "stopped")
        _named_topic(store, belong_to, "fresh")
        stopped = await apply("q1", "stopped")
        await apply("q2", stopped)
        await familiar.prepare_topic("NEW_TOPIC", "", belong_to)  # 空话题
        clock.advance(100)
        fresh = await apply("fresh", "fresh")
        first_scan = await familiar.scan_topics_once()
        await _wait_until(lambda: len(entries()) == 1)
        # 刚写入的话题只用来说明没停下够久的话题不开始，之后删掉，免得它停下够久时也写一条。
        await familiar.delete_topic(belong_to, fresh)
        clock.advance(100)
        after_entry = await familiar.scan_topics_once()
        await apply("q3", stopped)
        clock.advance(100)
        after_new_turn = await familiar.scan_topics_once()
        await _wait_until(lambda: len(entries()) == 2)

        assert (first_scan, after_entry, after_new_turn) == ([stopped], [], [stopped])
        assert [(entry.text, entry.covered_until) for entry in entries()] == [
            ("讨论了发布顺序", 2),
            ("定下先发 staging", 3),
        ]
        second_input = llm.calls[1].messages[1]["content"]
        assert second_input.startswith(
            "[旧进展记录]\n- 讨论了发布顺序\n\n[已折叠轮次的摘要]\n无\n\n[新交互记录原文]\n"
        )
        assert "[Turn 3]\n[User]: q3" in second_input
        assert "q1" not in second_input and "q2" not in second_input

    @pytest.mark.asyncio
    async def test_one_scan_starts_an_entry_and_settles_the_same_topic(self, tmp_path):
        """写进展记录与沉淀在同一个话题扫描里检查：两者都到了时，同一轮既开始写一条、又沉淀，
        返回的话题只列一次。"""
        clock = _FakeClock()
        llm = ScriptedLLMService('{"entry": "讨论了发布顺序"}')
        familiar, store, _, _ = _make_familiar(
            tmp_path, clock=clock, settle_after=60, progress_record_after=30, writer_llm=llm
        )
        scope = _identity_scope()
        belong_to = scope.workspace_identity
        _named_topic(store, belong_to, "t1")
        topic_id = await familiar.receive_interaction(
            _payload("q1"),
            belong_to=belong_to,
            from_actor=scope.actor_identity,
            target_topic_id="t1",
            interaction_id="i-1",
        )
        clock.advance(100)

        assert await familiar.scan_topics_once() == [topic_id]
        assert store.get(belong_to, topic_id).settled_until == 1
        await _wait_until(lambda: len(store.get(belong_to, topic_id).progress_record) == 1)

    @pytest.mark.asyncio
    async def test_active_topic_gets_an_entry_once_its_unrecorded_turns_pile_up(self, tmp_path):
        """从不停下的话题，还没整理的交互积累超过阈值时开始写一条，没超过时不开始；写下一条之后
        两个维度都从它之后算：话题停下够久不再为同一段开始，之后的交互没积够时也不开始。"""
        clock = _FakeClock()
        llm = ScriptedLLMService('{"entry": "讨论了发布顺序"}')
        familiar, store, _, _ = _make_familiar(
            tmp_path,
            clock=clock,
            settle_after=999999,
            progress_record_after=30,
            progress_record_after_tokens=_VOLUME_TOKENS,
            writer_llm=llm,
        )
        scope = _identity_scope()
        belong_to = scope.workspace_identity
        _named_topic(store, belong_to, "t1")

        await _apply_to_topic(familiar, scope, "t1", _medium_turn("a"))
        below = await familiar.scan_topics_once()
        await _apply_to_topic(familiar, scope, "t1", _medium_turn("b"))
        over = await familiar.scan_topics_once()
        await _wait_until(lambda: len(store.get(belong_to, "t1").progress_record) == 1)
        clock.advance(100)
        stopped_after_entry = await familiar.scan_topics_once()
        await _apply_to_topic(familiar, scope, "t1", _medium_turn("c"))
        after_new_turn = await familiar.scan_topics_once()

        assert (below, over, stopped_after_entry, after_new_turn) == ([], ["t1"], [], [])
        assert [entry.covered_until for entry in store.get(belong_to, "t1").progress_record] == [2]

    @pytest.mark.asyncio
    async def test_unrecorded_turns_past_the_fold_boundary_are_written_from_their_summaries(
        self, tmp_path
    ):
        """还没整理的轮次开头已经被折叠时，材料是覆盖它们的折叠记录的摘要（跨过上一条位置的一条
        整条给出，更早的不给）与折叠之后的原文；这一条仍然覆盖上一条之后的全部轮次。"""
        llm = ScriptedLLMService('{"entry": "讨论了发布顺序"}', '{"entry": "定下先发 staging"}')
        familiar, store, working_set, _ = _make_familiar(
            tmp_path,
            engine_config=_fold_every_block_config(),
            summary_writer=RuleFoldSummaryWriter(),
            writer_llm=llm,
        )
        scope = _identity_scope()
        belong_to = scope.workspace_identity
        store.create(belong_to, topic_id="t1")
        _append_to_topic(store, working_set, scope, "t1", "q1", "q2")
        await familiar.fold_topic(belong_to, "t1")  # 第 1 轮
        await familiar.write_progress_entry(belong_to, "t1")  # 覆盖第 1–2 轮
        _append_to_topic(store, working_set, scope, "t1", "q3", "q4")
        await familiar.fold_topic(belong_to, "t1")  # 第 2–3 轮，跨过上一条的位置
        _append_to_topic(store, working_set, scope, "t1", "q5")
        await familiar.fold_topic(belong_to, "t1")  # 第 4 轮

        await familiar.write_progress_entry(belong_to, "t1")

        topic = store.get(belong_to, "t1")
        assert (topic.recorded_until, topic.folded_until) == (5, 4)
        [first, second] = topic.progress_record
        assert (second.from_turn_id, second.to_turn_id, second.covered_until) == (
            topic.interactions[2].turn.turn_id,
            topic.interactions[4].turn.turn_id,
            5,
        )
        first_input = llm.calls[0].messages[1]["content"]
        assert "[已折叠轮次的摘要]\n## 第 1 轮\n### 用户消息\n- 第 1 轮：q1\n\n" in first_input
        assert first_input.endswith("[Turn 2]\n[User]: q2\n[Assistant]: answer:q2")
        second_input = llm.calls[1].messages[1]["content"]
        assert second_input == (
            "[旧进展记录]\n- 讨论了发布顺序\n\n"
            "[已折叠轮次的摘要]\n"
            "## 第 2–3 轮\n### 用户消息\n- 第 2 轮：q2\n- 第 3 轮：q3\n\n"
            "## 第 4 轮\n### 用户消息\n- 第 4 轮：q4\n\n"
            "[新交互记录原文]\n[Turn 5]\n[User]: q5\n[Assistant]: answer:q5"
        )

    @pytest.mark.asyncio
    async def test_failed_entry_is_not_retried_until_the_topic_has_new_turns(self, tmp_path):
        """生成失败时话题不变；同一位置不再开始，有了新交互后再写，覆盖到新的位置。"""
        clock = _FakeClock()
        llm = ScriptedLLMService(
            ModelProviderError("provider down"),
            ModelProviderError("provider down"),
            '{"entry": "讨论了发布顺序"}',
        )
        familiar, store, working_set, _ = _make_familiar(
            tmp_path, clock=clock, settle_after=999999, progress_record_after=30, writer_llm=llm
        )
        scope = _identity_scope()
        belong_to = scope.workspace_identity
        _named_topic(store, belong_to, "t1")
        topic_id = await familiar.receive_interaction(
            _payload("q1"),
            belong_to=belong_to,
            from_actor=scope.actor_identity,
            target_topic_id="t1",
            interaction_id="i-1",
        )
        clock.advance(100)
        assert await familiar.scan_topics_once() == [topic_id]
        await _wait_until(lambda: working_set.progress_failed_until(belong_to, topic_id) == 1)

        clock.advance(100)
        retried_at_same_position = await familiar.scan_topics_once()
        await familiar.receive_interaction(
            _payload("q2"),
            belong_to=belong_to,
            from_actor=scope.actor_identity,
            target_topic_id=topic_id,
            interaction_id="i-2",
        )
        clock.advance(100)
        after_new_turn = await familiar.scan_topics_once()
        await _wait_until(lambda: len(store.get(belong_to, topic_id).progress_record) == 1)

        assert retried_at_same_position == []
        assert after_new_turn == [topic_id]
        assert [
            entry.covered_until for entry in store.get(belong_to, topic_id).progress_record
        ] == [2]

    @pytest.mark.asyncio
    async def test_topic_retired_while_writing_keeps_no_entry(self, tmp_path):
        """写一条不取 lease：生成期间手动沉淀并退役照常让话题退役，生成完成后这一条不记到退役话题的日志。"""
        generating = asyncio.Event()
        release = asyncio.Event()

        async def slow_entry(messages, params):
            generating.set()
            await release.wait()
            return '{"entry": "讨论了发布顺序"}'

        bus = Mock()
        familiar, store, _, bus = _make_familiar(
            tmp_path, bus=bus, writer_llm=CallbackLLMService(complete=slow_entry)
        )
        bus.request = AsyncMock(side_effect=_accept_settlement_task)
        scope = _identity_scope()
        belong_to = scope.workspace_identity
        _named_topic(store, belong_to, "t1")
        topic_id = await familiar.receive_interaction(
            _payload("q1"),
            belong_to=belong_to,
            from_actor=scope.actor_identity,
            target_topic_id="t1",
            interaction_id="i-1",
        )

        writing = asyncio.create_task(familiar.write_progress_entry(belong_to, topic_id))
        await asyncio.wait_for(generating.wait(), timeout=2)
        await familiar.settle_and_retire_topic(belong_to, topic_id)
        release.set()
        await asyncio.wait_for(writing, timeout=2)

        [(retired, _)] = (
            ShortTermMemoryStore(JsonlShortTermStorage(tmp_path / "topics")).load().retired
        )
        assert store.get(belong_to, topic_id) is None
        assert retired.topic_id == topic_id
        assert retired.progress_record == ()


# ========== 话题的维护：折叠与写进展记录的执行 ==========


def _blocking_entry_writer():
    """写进展记录的模型替身：停在生成上，直到测试放行；记下被调用了几次。"""
    generating = asyncio.Event()
    release = asyncio.Event()
    calls: list[int] = []

    async def complete(messages, params):
        calls.append(1)
        generating.set()
        await release.wait()
        return '{"entry": "讨论了发布顺序"}'

    return CallbackLLMService(complete=complete), generating, release, calls


def _maintenance_events(events: RecordingRuntimeEventSink) -> list[tuple]:
    """折叠与写进展记录的话题事件：类型、结局、原因与 data 的字段，按发出顺序。"""
    return [
        (event.event_type, event.status, event.reason, sorted(event.data))
        for event in events.events
        if event.event_type in {"topic.folded", "topic.progress_recorded"}
    ]


class TestTopicMaintenance:
    @pytest.mark.asyncio
    async def test_interaction_does_not_wait_for_a_progress_entry(self, tmp_path):
        """写进展记录不占用话题：写的期间到达的交互照常写入，不等它。"""
        clock = _FakeClock()
        llm, generating, release, _ = _blocking_entry_writer()
        familiar, store, _, _ = _make_familiar(
            tmp_path, clock=clock, settle_after=999999, progress_record_after=30, writer_llm=llm
        )
        scope = _identity_scope()
        belong_to = scope.workspace_identity
        _named_topic(store, belong_to, "t1")
        topic_id = await familiar.receive_interaction(
            _payload("q1"),
            belong_to=belong_to,
            from_actor=scope.actor_identity,
            target_topic_id="t1",
        )
        clock.advance(100)
        await familiar.scan_topics_once()
        await asyncio.wait_for(generating.wait(), timeout=1)

        await asyncio.wait_for(
            familiar.receive_interaction(
                _payload("q2"),
                belong_to=belong_to,
                from_actor=scope.actor_identity,
                target_topic_id=topic_id,
            ),
            timeout=1,
        )
        written_while_recording = store.get(belong_to, topic_id).interaction_count
        release.set()
        await _wait_until(lambda: len(store.get(belong_to, topic_id).progress_record) == 1)

        assert written_while_recording == 2
        assert [
            entry.covered_until for entry in store.get(belong_to, topic_id).progress_record
        ] == [1]

    @pytest.mark.asyncio
    async def test_a_topic_runs_at_most_one_maintenance_at_a_time(self, tmp_path):
        """一件维护还在做时，同一话题的下一次触发不开始，留到下一次判断。"""
        clock = _FakeClock()
        llm, generating, release, calls = _blocking_entry_writer()
        familiar, store, _, _ = _make_familiar(
            tmp_path, clock=clock, settle_after=999999, progress_record_after=30, writer_llm=llm
        )
        scope = _identity_scope()
        belong_to = scope.workspace_identity
        _named_topic(store, belong_to, "t1")
        topic_id = await familiar.receive_interaction(
            _payload("q1"),
            belong_to=belong_to,
            from_actor=scope.actor_identity,
            target_topic_id="t1",
        )
        clock.advance(100)

        first = await familiar.scan_topics_once()
        await asyncio.wait_for(generating.wait(), timeout=1)
        clock.advance(100)
        again = await familiar.scan_topics_once()
        release.set()
        await _wait_until(lambda: len(store.get(belong_to, topic_id).progress_record) == 1)

        assert (first, again, len(calls)) == ([topic_id], [], 1)

    @pytest.mark.asyncio
    async def test_finished_maintenance_emits_its_topic_event(self, tmp_path):
        """折叠与写进展记录开始时各发一次结局为 started 的同类事件；写下一条折叠记录发出
        topic.folded，写下一条进展记录发出 topic.progress_recorded，结局为 completed，带耗时。"""
        clock = _FakeClock()
        events = RecordingRuntimeEventSink()
        familiar, store, _, _ = _make_familiar(
            tmp_path,
            clock=clock,
            settle_after=999999,
            progress_record_after=30,
            engine_config=_fold_every_block_config(),
            summary_writer=_folding_writer(),
            writer_llm=ScriptedLLMService('{"entry": "讨论了发布顺序"}'),
            events=events,
        )
        scope = _identity_scope()
        workspace = scope.workspace_identity
        _named_topic(store, workspace, "t1")
        await _apply_to_topic(familiar, scope, "t1", "a", "b")
        await _wait_until(lambda: store.get(workspace, "t1").folds != ())
        clock.advance(100)
        await familiar.scan_topics_once()
        await _wait_until(lambda: store.get(workspace, "t1").progress_record != ())

        assert _maintenance_events(events) == [
            ("topic.folded", "started", None, []),
            ("topic.folded", "completed", None, ["duration_ms"]),
            ("topic.progress_recorded", "started", None, []),
            ("topic.progress_recorded", "completed", None, ["duration_ms"]),
        ]

    @pytest.mark.asyncio
    async def test_failed_maintenance_is_reported_without_touching_the_topic(
        self, tmp_path, caplog
    ):
        """折叠与写进展记录失败时话题不变；各记一条带原因码的日志，并发出结局为 failed 的事件，
        带原因码与异常类名。"""
        clock = _FakeClock()
        events = RecordingRuntimeEventSink()
        writer = Mock()
        writer.generate_summary = AsyncMock(side_effect=RuntimeError("summary writer down"))
        familiar, store, _, _ = _make_familiar(
            tmp_path,
            clock=clock,
            settle_after=999999,
            progress_record_after=30,
            engine_config=_fold_every_block_config(),
            summary_writer=writer,
            writer_llm=ScriptedLLMService(
                ModelProviderError("provider down"), ModelProviderError("provider down")
            ),
            events=events,
        )
        scope = _identity_scope()
        workspace = scope.workspace_identity
        _named_topic(store, workspace, "t1")
        await _apply_to_topic(familiar, scope, "t1", "a", "b")
        await _wait_until(lambda: len(_maintenance_events(events)) == 2)
        clock.advance(100)
        await familiar.scan_topics_once()
        await _wait_until(lambda: len(_maintenance_events(events)) == 4)

        topic = store.get(workspace, "t1")
        assert (topic.folds, topic.progress_record, topic.interaction_count) == ((), (), 2)
        assert _maintenance_events(events) == [
            ("topic.folded", "started", None, []),
            ("topic.folded", "failed", "topic_fold_failed", ["duration_ms", "error_class"]),
            ("topic.progress_recorded", "started", None, []),
            (
                "topic.progress_recorded",
                "failed",
                "progress_record_failed",
                ["duration_ms", "error_class"],
            ),
        ]
        logged = [record.getMessage() for record in caplog.records]
        assert any("reason=topic_fold_failed, topic_id=t1" in message for message in logged)
        assert any("reason=progress_record_failed, topic_id=t1" in message for message in logged)

    @pytest.mark.asyncio
    async def test_closing_maintenance_cancels_running_work_and_starts_no_more(self, tmp_path):
        """关闭维护时进行中的折叠被取消、话题不变并放开；之后的写入不再开始折叠。"""
        summarizing = asyncio.Event()
        cancelled = asyncio.Event()
        summary_calls: list[int] = []

        async def summarize(blocks_to_fold, **_context):
            summary_calls.append(1)
            summarizing.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        writer = Mock()
        writer.generate_summary = AsyncMock(side_effect=summarize)
        familiar, store, _, _ = _make_familiar(
            tmp_path, engine_config=_fold_every_block_config(), summary_writer=writer
        )
        scope = _identity_scope()
        workspace = scope.workspace_identity
        store.create(workspace, topic_id="t1")
        await _apply_to_topic(familiar, scope, "t1", "a", "b")
        await asyncio.wait_for(summarizing.wait(), timeout=1)

        await familiar.close_maintenance()
        await asyncio.wait_for(_apply_to_topic(familiar, scope, "t1", "c"), timeout=1)

        topic = store.get(workspace, "t1")
        assert cancelled.is_set()
        assert (topic.folds, topic.interaction_count) == ((), 3)
        assert len(summary_calls) == 1

    @pytest.mark.asyncio
    async def test_fold_check_error_after_the_write_keeps_the_interaction_written(
        self, tmp_path, monkeypatch
    ):
        """这一轮已经写入：之后判断要不要折叠出错时只记日志，这一轮仍然成功，不会被重新提交。"""
        familiar, store, _, _ = _make_familiar(tmp_path)
        scope = _identity_scope()
        workspace = scope.workspace_identity
        store.create(workspace, topic_id="t1")

        def unavailable(belong_to, topic_id):
            raise RuntimeError("topic store unavailable")

        monkeypatch.setattr(familiar, "needs_fold", unavailable)

        topic_id = await familiar.receive_interaction(
            _payload(), belong_to=workspace, from_actor=scope.actor_identity, target_topic_id="t1"
        )

        assert topic_id == "t1"
        assert store.get(workspace, "t1").block_count == 1


# ========== 命名 ==========

_NAMING_OUTPUT = '{"title": "部署贪吃蛇", "summary": "讨论贪吃蛇游戏的部署步骤"}'


def _blocking_naming_llm():
    """命名的模型替身：停在生成上，直到测试放行；记下被调用了几次与是否被取消。"""
    generating = asyncio.Event()
    release = asyncio.Event()
    cancelled = asyncio.Event()
    calls: list[int] = []

    async def complete(messages, params):
        calls.append(1)
        generating.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return _NAMING_OUTPUT

    return CallbackLLMService(complete=complete), generating, release, cancelled, calls


def _naming_events(events: RecordingRuntimeEventSink) -> list[tuple]:
    """命名的话题事件：类型、结局、原因与 data 的字段，按发出顺序。"""
    return [
        (event.event_type, event.status, event.reason, sorted(event.data))
        for event in events.events
        if event.event_type == "topic.named"
    ]


class TestNaming:
    @pytest.mark.asyncio
    async def test_unnamed_topic_is_named_once_after_its_first_interaction(self, tmp_path):
        """第一轮交互应用之后命名：标题与摘要换成命名写下的，发出 topic.named；话题已经命名之后，
        后来的交互不再命名。"""
        events = RecordingRuntimeEventSink()
        llm = ScriptedLLMService(_NAMING_OUTPUT)
        familiar, store, _, _ = _make_familiar(tmp_path, writer_llm=llm, events=events)
        scope = _identity_scope()
        workspace = scope.workspace_identity

        topic_id = await familiar.receive_interaction(
            _payload("贪吃蛇怎么部署"),
            belong_to=workspace,
            from_actor=scope.actor_identity,
            interaction_id="i-1",
        )
        await _wait_until(lambda: store.get(workspace, topic_id).named)
        await familiar.receive_interaction(
            _payload("继续"),
            belong_to=workspace,
            from_actor=scope.actor_identity,
            target_topic_id=topic_id,
            interaction_id="i-2",
        )

        assert await familiar.name_topic(workspace, topic_id) is False
        topic = store.get(workspace, topic_id)
        assert (topic.topic_title, topic.topic_summary) == (
            "部署贪吃蛇",
            "讨论贪吃蛇游戏的部署步骤",
        )
        assert len(llm.calls) == 1
        assert _naming_events(events) == [
            ("topic.named", "started", None, []),
            ("topic.named", "completed", None, ["duration_ms"]),
        ]

    @pytest.mark.asyncio
    async def test_failed_naming_writes_nothing_and_is_retried_after_the_next_interaction(
        self, tmp_path, caplog
    ):
        """命名的输出不合格时不写，话题保持建立时的标题与摘要；记一条带原因码的日志，发出结局为
        failed 的 topic.named。下一轮交互应用之后话题仍未命名，再做一次。"""
        events = RecordingRuntimeEventSink()
        llm = ScriptedLLMService("不是 JSON", _NAMING_OUTPUT)
        familiar, store, _, _ = _make_familiar(tmp_path, writer_llm=llm, events=events)
        scope = _identity_scope()
        workspace = scope.workspace_identity

        topic_id = await familiar.receive_interaction(
            _payload("贪吃蛇怎么部署"),
            belong_to=workspace,
            from_actor=scope.actor_identity,
            interaction_id="i-1",
        )
        await _wait_until(lambda: len(_naming_events(events)) == 2)
        after_failure = store.get(workspace, topic_id)
        await familiar.receive_interaction(
            _payload("继续"),
            belong_to=workspace,
            from_actor=scope.actor_identity,
            target_topic_id=topic_id,
            interaction_id="i-2",
        )
        await _wait_until(lambda: store.get(workspace, topic_id).named)

        assert (after_failure.topic_title, after_failure.topic_summary, after_failure.named) == (
            "新建话题",
            "贪吃蛇怎么部署",
            False,
        )
        assert store.get(workspace, topic_id).topic_title == "部署贪吃蛇"
        assert _naming_events(events) == [
            ("topic.named", "started", None, []),
            ("topic.named", "failed", "topic_naming_failed", ["duration_ms", "error_class"]),
            ("topic.named", "started", None, []),
            ("topic.named", "completed", None, ["duration_ms"]),
        ]
        failed = next(event for event in events.events if event.status == "failed")
        assert failed.data["error_class"] == "JSONParseError"
        logged = [record.getMessage() for record in caplog.records]
        assert any(
            f"reason=topic_naming_failed, topic_id={topic_id}" in message for message in logged
        )

    @pytest.mark.asyncio
    async def test_interactions_do_not_wait_for_naming(self, tmp_path):
        """命名不占用话题：第一轮在命名之前返回，命名期间到达的一轮照常写入；命名还在做时，这一轮
        不再开始一次命名。"""
        llm, generating, release, _, calls = _blocking_naming_llm()
        familiar, store, _, _ = _make_familiar(tmp_path, writer_llm=llm)
        scope = _identity_scope()
        workspace = scope.workspace_identity

        topic_id = await asyncio.wait_for(
            familiar.receive_interaction(
                _payload("贪吃蛇怎么部署"), belong_to=workspace, from_actor=scope.actor_identity
            ),
            timeout=1,
        )
        await asyncio.wait_for(generating.wait(), timeout=1)
        await asyncio.wait_for(
            familiar.receive_interaction(
                _payload("继续"),
                belong_to=workspace,
                from_actor=scope.actor_identity,
                target_topic_id=topic_id,
            ),
            timeout=1,
        )
        written_while_naming = store.get(workspace, topic_id).interaction_count
        release.set()
        await _wait_until(lambda: store.get(workspace, topic_id).named)

        assert written_while_naming == 2
        assert len(calls) == 1

    @pytest.mark.asyncio
    async def test_topic_retired_while_naming_keeps_no_naming(self, tmp_path):
        """命名期间手动沉淀并退役照常让话题退役，命名写完后不记到退役话题的日志。"""
        llm, generating, release, _, _ = _blocking_naming_llm()
        familiar, store, working_set, bus = _make_familiar(tmp_path, writer_llm=llm)
        bus.request = AsyncMock(side_effect=_accept_settlement_task)
        scope = _identity_scope()
        workspace = scope.workspace_identity
        store.create(workspace, topic_id="t1")
        _append_to_topic(store, working_set, scope, "t1", "q1")

        naming = asyncio.create_task(familiar.name_topic(workspace, "t1"))
        await asyncio.wait_for(generating.wait(), timeout=1)
        await familiar.settle_and_retire_topic(workspace, "t1")
        release.set()
        written = await asyncio.wait_for(naming, timeout=1)

        [(retired, _)] = (
            ShortTermMemoryStore(JsonlShortTermStorage(tmp_path / "topics")).load().retired
        )
        assert written is False
        assert (retired.topic_id, retired.topic_title, retired.named) == ("t1", "新建话题", False)

    @pytest.mark.asyncio
    async def test_closing_maintenance_cancels_naming_and_writes_nothing(self, tmp_path):
        """关闭话题的维护时进行中的命名被取消：话题保持建立时的标题，只留下开始时的事件、不发结局；
        之后的交互不再命名。"""
        events = RecordingRuntimeEventSink()
        llm, generating, _, cancelled, calls = _blocking_naming_llm()
        familiar, store, _, _ = _make_familiar(tmp_path, writer_llm=llm, events=events)
        scope = _identity_scope()
        workspace = scope.workspace_identity
        topic_id = await familiar.receive_interaction(
            _payload("贪吃蛇怎么部署"), belong_to=workspace, from_actor=scope.actor_identity
        )
        await asyncio.wait_for(generating.wait(), timeout=1)

        await familiar.close_maintenance()
        await familiar.receive_interaction(
            _payload("继续"),
            belong_to=workspace,
            from_actor=scope.actor_identity,
            target_topic_id=topic_id,
        )

        topic = store.get(workspace, topic_id)
        assert cancelled.is_set()
        assert (topic.topic_title, topic.named, topic.interaction_count) == ("新建话题", False, 2)
        assert _naming_events(events) == [("topic.named", "started", None, [])]
        assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [KeyError("handler bug"), asyncio.CancelledError()])
async def test_settle_and_retire_unknown_failure_keeps_topic_and_propagates(tmp_path, failure):
    """未知接纳结果与取消不改判明确拒绝；保留材料并释放占用，供后续核实。"""
    familiar, store, _, bus = _make_familiar(tmp_path)
    scope = _identity_scope()
    topic_id = await familiar.receive_interaction(
        _payload("question", "answer"),
        belong_to=scope.workspace_identity,
        from_actor=scope.actor_identity,
        target_topic_id="NEW_TOPIC",
    )
    before = store.get(scope.workspace_identity, topic_id)
    bus.request = AsyncMock(side_effect=failure)

    with pytest.raises(type(failure)) as caught:
        await familiar.settle_and_retire_topic(scope.workspace_identity, topic_id)

    assert caught.value is failure
    assert store.get(scope.workspace_identity, topic_id) == before
    # 释放占用后仍可由拥有者操作话题；失败不能留下永久 busy 状态。
    result = await familiar.delete_topic(scope.workspace_identity, topic_id)
    assert result.removed is True
    assert store.get(scope.workspace_identity, topic_id) is None
