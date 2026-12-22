"""Topic 访问链路与 Workspace hard boundary 集成测试。

驱动真实组件协作：
    TopicManagementService / InteractionSubmissionService → 本地总线（生产局部路由表）→
    TopicFamiliar → TopicRuntime → 各 Workspace 的话题库（临时目录）；读详情时另经
    ShortTermFamiliar → 临时目录中的 SQLite 短期库

测试验证话题的全局身份、Workspace 归属校验与只为建立过话题的 Workspace 留下话题库、为一轮确认话题
（确认已有话题、建立新话题）的可观察结果，读取选中话题不改变话题池，公开读取以取得概况时的事实为准（两次请求之间的追加、改名与
换出不改变结果），以及后台读者经局部路由在重启后发现池外话题的新轮次、按固定位置回读原文与计量，
计量只在给出的 Workspace 中读取；按标识读池外话题的详情不改变话题池，进展取自短期库，读取期间
收到的新一轮不混入结果；列表只带进展条数与末条，第 4 条写成前后列表、详情与话题路由读到的随之变化，
已经取得的列表项不变，不配置写作者重启后照样读到，停用短期记忆时话题本身照常列出与查看；没有写作者时读
进展读到一半关停：新的读取被拒，这次读取先于短期库关闭完成，停用一次再启用后进展原样还在；提交等待到期与
交接被拒的区别：等待到期的一轮照常写成并处理结果，被拒的一轮没有交出。
"""

import asyncio
import sqlite3
import threading
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

import pytest

from hivememory.components.events.bus import RecordingRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.config.gateway import TopicRouterConfig
from hivememory.core.errors import ResourceNotFoundError, ResourceUnavailableError
from hivememory.core.models import ProgressEntry
from hivememory.engines.gateway.topic_router import TopicRouterEngine
from hivememory.memory_library.short_term import ShortTermMemoryStore, SQLiteShortTermStorage
from hivememory.memory_library.topics.file_storage import workspace_directory_name
from hivememory.patchouli.application import (
    InteractionSubmissionService,
    TopicManagementService,
)
from hivememory.patchouli.contracts.errors import (
    InteractionAdmissionUnavailableError,
    InteractionApplyUnavailableError,
)
from hivememory.patchouli.contracts.local_routes import (
    PatchouliLocalRoutes,
    read_topic_interactions,
)
from hivememory.patchouli.services.topics import NEW_TOPIC
from tests.helpers.llm import DEFAULT_LLM_PARAMS, ScriptedLLMService
from tests.helpers.sessions import make_interaction
from tests.helpers.topics import open_topic_services
from tests.helpers.workspace import make_identity_scope

MAIN = make_identity_scope(user_id="u1", agent_id="a1", workspace_id="main_workspace")
ISOLATED = make_identity_scope(user_id="u1", agent_id="a1", workspace_id="isolation_workspace")


@asynccontextmanager
async def _topic_boundary(
    tmp_path, *, pool_capacity: int = 5
) -> AsyncIterator[tuple[TopicManagementService, InteractionSubmissionService]]:
    """组装经本地总线共用一个话题使魔的话题管理与交互提交服务；不配置命名模型。"""
    async with open_topic_services(tmp_path / "topics", pool_capacity=pool_capacity) as services:
        yield services.topics, services.submissions


async def _new_topic(topics: TopicManagementService, scope, interaction_id: str) -> str:
    return await topics.prepare_topic(
        identity_scope=scope,
        interaction_id=interaction_id,
        target_topic_id=NEW_TOPIC,
        user_message=f"{interaction_id} 的请求",
    )


@pytest.mark.asyncio
async def test_get_topic_data_is_pure_read(tmp_path):
    """读取选中话题返回元信息与最近几轮，不算一次访问：话题池的先后不变。"""
    async with _topic_boundary(tmp_path) as (topics, submissions):
        older, newer = [
            (
                await submissions.submit_interaction(
                    identity_scope=MAIN,
                    interaction=make_interaction(interaction_id, "问题", "回答"),
                    target_topic_id=NEW_TOPIC,
                    origin="workspace_port",
                )
            ).topic_id
            for interaction_id in ("i-older", "i-newer")
        ]
        result = await topics.get_topic_data(identity_scope=MAIN, topic_id=older, recent_limit=5)
        pool = [
            item.overview.topic.topic_id
            for item in await topics.list_active_topics(identity_scope=MAIN)
        ]

    assert result.topic.topic_id == older
    assert [placed.interaction.interaction_id for placed in result.interactions] == ["i-older"]
    assert pool == [newer, older]


@pytest.mark.asyncio
async def test_topics_of_different_workspaces_are_distinct_and_hidden_from_each_other(tmp_path):
    """捕获 Topic ID 被错误建模为 Workspace-local、进而允许跨域读写，或只读一个没有话题的 Workspace 就为它
    建库的缺陷。"""
    other_user = make_identity_scope(user_id="u2", agent_id="a1", workspace_id="main_workspace")
    async with _topic_boundary(tmp_path) as (topics, _):
        main_topic = await _new_topic(topics, MAIN, "i-main")
        isolated_topic = await _new_topic(topics, ISOLATED, "i-isolated")

        own_reads = [
            await topics.get_topic_data(identity_scope=MAIN, topic_id=main_topic, recent_limit=1),
            await topics.get_topic_data(
                identity_scope=ISOLATED, topic_id=isolated_topic, recent_limit=1
            ),
        ]
        foreign_reads = [
            await topics.get_topic_data(
                identity_scope=ISOLATED, topic_id=main_topic, recent_limit=1
            ),
            await topics.get_topic_data(
                identity_scope=MAIN, topic_id=isolated_topic, recent_limit=1
            ),
            await topics.get_topic_data(
                identity_scope=other_user, topic_id=main_topic, recent_limit=1
            ),
        ]
        listed = {
            name: [
                item.overview.topic.topic_id
                for item in await topics.list_active_topics(
                    identity_scope=scope, include_empty=True
                )
            ]
            for name, scope in (("main", MAIN), ("isolated", ISOLATED), ("other", other_user))
        }

    assert main_topic != isolated_topic
    assert [read.topic.topic_id for read in own_reads] == [main_topic, isolated_topic]
    assert foreign_reads == [None, None, None]
    assert listed == {"main": [main_topic], "isolated": [isolated_topic], "other": []}
    assert {library.name for library in (tmp_path / "topics").iterdir()} == {
        workspace_directory_name(scope.workspace_identity) for scope in (MAIN, ISOLATED)
    }


@pytest.mark.asyncio
async def test_foreign_topic_id_is_rejected_without_touching_the_local_pool(tmp_path):
    """捕获异域 Topic ID 被静默回退为本域新话题，或在拒绝之前先换出本域话题的缺陷：拒绝之后本域
    话题池不变，这一轮也没有登记归属，可以重新确认。"""
    async with _topic_boundary(tmp_path, pool_capacity=1) as (topics, _):
        isolated_topic = await _new_topic(topics, ISOLATED, "i-isolated")
        main_topic = await _new_topic(topics, MAIN, "i-main")

        with pytest.raises(ResourceNotFoundError):
            await topics.prepare_topic(
                identity_scope=ISOLATED,
                interaction_id="i-foreign",
                target_topic_id=main_topic,
                user_message="不应创建",
            )

        isolated_pool = [
            item.overview.topic.topic_id
            for item in await topics.list_active_topics(identity_scope=ISOLATED, include_empty=True)
        ]
        placement = await topics.topic_of_interaction(
            identity_scope=ISOLATED, interaction_id="i-foreign"
        )
        main_read = await topics.get_topic_data(
            identity_scope=MAIN, topic_id=main_topic, recent_limit=1
        )

    assert isolated_pool == [isolated_topic]
    assert placement is None
    assert main_read.topic.topic_id == main_topic


@pytest.mark.asyncio
async def test_prepare_new_topic_creates_topic_in_scope_workspace_from_user_message(tmp_path):
    """捕获建立新话题时归属取错 Workspace，或这一轮的用户消息在路由之间错位、丢失的缺陷。"""
    async with _topic_boundary(tmp_path) as (topics, _):
        topic_id = await topics.prepare_topic(
            identity_scope=MAIN,
            interaction_id="i-snake",
            target_topic_id=NEW_TOPIC,
            user_message="部署贪吃蛇",
        )
        [item] = await topics.list_active_topics(identity_scope=MAIN, include_empty=True)
        placement = await topics.topic_of_interaction(identity_scope=MAIN, interaction_id="i-snake")

    assert item.overview.topic.topic_id == topic_id
    assert item.overview.topic.workspace_identity == MAIN.workspace_identity
    assert (item.overview.topic.topic_title, item.overview.topic.topic_summary) == (
        "新建话题",
        "部署贪吃蛇",
    )
    assert placement == topic_id


async def _submit(submissions: InteractionSubmissionService, interaction_id: str, target: str):
    result = await submissions.submit_interaction(
        identity_scope=MAIN,
        interaction=make_interaction(interaction_id, f"{interaction_id} 的请求", "回答"),
        target_topic_id=target,
        origin="workspace_port",
    )
    return result.topic_id


@pytest.mark.asyncio
async def test_the_pool_list_keeps_what_its_overview_said_when_the_topic_changes_meanwhile(
    tmp_path,
):
    """捕获池内列表在回读原文前重新取材的缺陷：两次请求之间 A 收到第 2 轮、被改名并被换出池外，
    列表项仍是概况取得时的 A，只到第 1 轮、标题未改，末轮节选来自第 1 轮。"""
    async with open_topic_services(tmp_path / "topics", pool_capacity=1) as services:
        workspace = MAIN.workspace_identity
        a = await _submit(services.submissions, "I1", NEW_TOPIC)
        read_interactions = services.familiar.read_interactions

        async def changing_read(ranges, *, belong_to, view="full"):
            await _submit(services.submissions, "I2", a)
            await services.runtime.run(
                lambda: services.store.update_metadata(
                    workspace,
                    a,
                    seen_title="新建话题",
                    seen_summary="I1 的请求",
                    topic_title="改过的标题",
                    topic_summary="",
                ),
            )
            await _new_topic(services.topics, MAIN, "i-other")
            return await read_interactions(ranges, belong_to=belong_to, view=view)

        services.bus.unregister(PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS)
        services.bus.register(PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS, changing_read)
        [item] = await services.topics.list_active_topics(identity_scope=MAIN)

    overview = item.overview
    assert (overview.topic.topic_id, overview.interaction_count, overview.topic.topic_title) == (
        a,
        1,
        "新建话题",
    )
    assert item.last_turn_excerpt.user == "I1 的请求"


@pytest.mark.asyncio
async def test_a_topic_out_of_the_pool_is_read_by_id_with_its_written_progress(tmp_path):
    """A 有三轮，第 1 条进展覆盖第 1～2 轮，已换出池外。按标识读详情：进展取自短期库，未整理的是
    第 3 轮，话题池与次序不变；再读一次时 A 在回读原文前收到第 4 轮，结果仍止于概况中的第 3 轮。"""
    workspace = MAIN.workspace_identity
    storage = SQLiteShortTermStorage(tmp_path / "short_term.db")
    async with open_topic_services(
        tmp_path / "topics", pool_capacity=1, short_term_store=ShortTermMemoryStore(storage)
    ) as services:
        a = await _submit(services.submissions, "I1", NEW_TOPIC)
        for interaction_id in ("I2", "I3"):
            await _submit(services.submissions, interaction_id, a)
        await storage.append_entry(
            workspace,
            ProgressEntry(
                topic_id=a,
                entry_number=1,
                text="确认了发布顺序",
                written_at=1.0,
                first_position=1,
                last_position=2,
                from_interaction_id="I1",
                to_interaction_id="I2",
                to_event_seq=1,
            ),
        )
        other = await _submit(services.submissions, "J1", NEW_TOPIC)
        pool_before = await _pool_ids(services.topics)
        detail = await services.topics.get_topic_detail(identity_scope=MAIN, topic_id=a)
        pool_after = await _pool_ids(services.topics)

        read_interactions = services.familiar.read_interactions

        async def read_after_a_new_turn(ranges, *, belong_to, view="full"):
            await _submit(services.submissions, "I4", a)
            return await read_interactions(ranges, belong_to=belong_to, view=view)

        services.bus.unregister(PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS)
        services.bus.register(PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS, read_after_a_new_turn)
        during_a_new_turn = await services.topics.get_topic_detail(identity_scope=MAIN, topic_id=a)

    assert pool_before == pool_after == [other]
    for read in (detail, during_a_new_turn):
        assert read.overview.interaction_count == 3
        assert [entry.text for entry in read.progress_entries] == ["确认了发布顺序"]
        assert read.unrecorded_turn_count == 1
        assert [turn.turn_number for turn in read.unrecorded_turns] == [3]
        assert read.last_turn.user == "I3 的请求"


def _written(topic_id: str, number: int, first: int, last: int) -> ProgressEntry:
    return ProgressEntry(
        topic_id=topic_id,
        entry_number=number,
        text=f"第 {number} 条：第 {first}～{last} 轮的进展",
        written_at=float(number),
        first_position=first,
        last_position=last,
        from_interaction_id=f"I{first}",
        to_interaction_id=f"I{last}",
        to_event_seq=1,
    )


@pytest.mark.asyncio
async def test_list_detail_and_routing_follow_the_fourth_entry_across_a_restart(tmp_path):
    """A 有 14 轮，前三条进展覆盖到第 13 轮。第 4 条写成之前，列表是 3 条、详情有 1 轮未整理；写成
    之后列表是 4 条、详情没有未整理，先前取得的列表项不变，话题路由读到第 4 条。不配置写作者重启后照样
    读到 4 条；停用短期记忆时话题本身照常列出与查看，进展为空值。"""
    workspace = MAIN.workspace_identity
    storage = SQLiteShortTermStorage(tmp_path / "short_term.db")
    async with open_topic_services(
        tmp_path / "topics", short_term_store=ShortTermMemoryStore(storage)
    ) as services:
        a = await _submit(services.submissions, "I1", NEW_TOPIC)
        for position in range(2, 15):
            await _submit(services.submissions, f"I{position}", a)
        for number, (first, last) in enumerate(((1, 3), (4, 8), (9, 13)), 1):
            await storage.append_entry(workspace, _written(a, number, first, last))
        [before] = await services.topics.list_active_topics(identity_scope=MAIN)
        detail_before = await services.topics.get_topic_detail(identity_scope=MAIN, topic_id=a)
        await storage.append_entry(workspace, _written(a, 4, 14, 14))
        [after] = await services.topics.list_active_topics(identity_scope=MAIN)
        detail_after = await services.topics.get_topic_detail(identity_scope=MAIN, topic_id=a)

    assert (before.progress_count, before.latest_progress) == (3, "第 3 条：第 9～13 轮的进展")
    assert (detail_before.unrecorded_turn_count, len(detail_before.progress_entries)) == (1, 3)
    assert [turn.turn_number for turn in detail_before.unrecorded_turns] == [14]
    assert (after.progress_count, after.latest_progress) == (4, "第 4 条：第 14～14 轮的进展")
    assert (detail_after.unrecorded_turn_count, len(detail_after.progress_entries)) == (0, 4)

    llm = ScriptedLLMService(f'{{"intent":"continue","target_topic":"{a}"}}')
    router = TopicRouterEngine(
        config=TopicRouterConfig(), llm_service=llm, llm_params=DEFAULT_LLM_PARAMS
    )
    await router.route("继续", topics=(after,))
    assert "第 4 条：第 14～14 轮的进展" in llm.calls[-1].messages[1]["content"]

    restarted = ShortTermMemoryStore(SQLiteShortTermStorage(tmp_path / "short_term.db"))
    async with open_topic_services(tmp_path / "topics", short_term_store=restarted) as services:
        [listed] = await services.topics.list_active_topics(identity_scope=MAIN)
        reread = await services.topics.get_topic_detail(identity_scope=MAIN, topic_id=a)
    async with open_topic_services(tmp_path / "topics") as services:
        [disabled] = await services.topics.list_active_topics(identity_scope=MAIN)
        without_short_term = await services.topics.get_topic_detail(identity_scope=MAIN, topic_id=a)

    assert (listed.progress_count, len(reread.progress_entries)) == (4, 4)
    assert (disabled.overview.interaction_count, disabled.progress_count) == (14, None)
    assert without_short_term.overview.interaction_count == 14
    assert (without_short_term.progress_entries, without_short_term.unrecorded_turn_count) == (
        None,
        None,
    )
    assert without_short_term.last_turn.user == "I14 的请求"


class _HeldRead(sqlite3.Connection):
    """短期库的连接：``hold`` 为真时，读取条目的语句停到 ``release``；记下读完与关闭连接的先后。"""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.hold = False
        self.held = threading.Event()
        self.release = threading.Event()
        self.order: list[str] = []

    def execute(self, sql, *args):
        if self.hold and sql.startswith("SELECT topic_id"):
            self.hold = False
            self.held.set()
            assert self.release.wait(timeout=5)
            self.order.append("read")
        return super().execute(sql, *args)

    def close(self) -> None:
        self.order.append("closed")
        super().close()


@pytest.mark.asyncio
async def test_a_read_in_progress_finishes_before_a_stop_without_a_writer_closes_the_store(
    tmp_path, monkeypatch
):
    """A 已写到第 8 轮，重启时没有配置写作者。读进展已经交给线程、还没读出时关停。"""
    workspace, database = MAIN.workspace_identity, tmp_path / "short_term.db"
    storage = SQLiteShortTermStorage(database)
    async with open_topic_services(
        tmp_path / "topics", short_term_store=ShortTermMemoryStore(storage)
    ) as services:
        a = await _submit(services.submissions, "I1", NEW_TOPIC)
        for position in range(2, 9):
            await _submit(services.submissions, f"I{position}", a)
        await storage.append_entry(workspace, _written(a, 1, 1, 8))

    connections: list[_HeldRead] = []
    connect = sqlite3.connect

    def holding_connect(target, *args, **kwargs):
        if Path(target) != database:
            return connect(target, *args, **kwargs)
        connections.append(connect(target, *args, factory=_HeldRead, **kwargs))
        return connections[-1]

    def reader(services):
        return services.bus.request(
            PatchouliLocalRoutes.SHORT_TERM_READ_ENTRIES, a, belong_to=workspace
        )

    async with AsyncExitStack() as stack:
        with monkeypatch.context() as patched:
            patched.setattr(sqlite3, "connect", holding_connect)
            services = await stack.enter_async_context(
                open_topic_services(
                    tmp_path / "topics",
                    short_term_store=ShortTermMemoryStore(SQLiteShortTermStorage(database)),
                )
            )
        (connection,) = connections
        connection.hold = True
        reading = asyncio.create_task(reader(services))
        assert await asyncio.to_thread(connection.held.wait, 5)
        stopping = asyncio.create_task(stack.aclose())
        await asyncio.sleep(0)
        with pytest.raises(ResourceUnavailableError) as refused:
            await reader(services)
        connection.release.set()
        read = await reading
        await stopping

    assert refused.value.details == {"resource": "short_term", "reason": "shutting_down"}
    assert read == (_written(a, 1, 1, 8),)
    assert connection.order == ["read", "closed"]

    before = database.read_bytes()
    async with open_topic_services(tmp_path / "topics") as services:
        with pytest.raises(ResourceUnavailableError) as disabled:
            await reader(services)
    assert disabled.value.details["reason"] == "short_term_disabled"
    assert database.read_bytes() == before
    async with open_topic_services(
        tmp_path / "topics",
        short_term_store=ShortTermMemoryStore(SQLiteShortTermStorage(database)),
    ) as services:
        detail = await services.topics.get_topic_detail(identity_scope=MAIN, topic_id=a)
    assert detail.progress_entries == read


async def _pool_ids(topics: TopicManagementService) -> list[str]:
    return [
        item.overview.topic.topic_id
        for item in await topics.list_active_topics(identity_scope=MAIN)
    ]


@pytest.mark.asyncio
async def test_a_background_reader_finds_new_turns_outside_the_pool_after_a_restart(tmp_path):
    """读者只整理到 A 的第 1 轮。重启后 A 在池外、也没有新请求，仍能找到 A 的库与它的第 2、3 轮；核对之后
    收到的第 4 轮由增量接上；回读第 2～4 轮时即使第 5 轮已经到来，也只交回这三轮。"""
    root = tmp_path / "topics"
    workspace = MAIN.workspace_identity
    async with open_topic_services(root, pool_capacity=1) as services:
        a = await _submit(services.submissions, "A1", NEW_TOPIC)
        for interaction_id in ("A2", "A3"):
            await _submit(services.submissions, interaction_id, a)
        await _new_topic(services.topics, MAIN, "i-other")

    async with open_topic_services(root, pool_capacity=1) as services:
        bus = services.bus
        libraries = await bus.request(PatchouliLocalRoutes.TOPIC_LIST_WORKSPACES)
        checked, end = await bus.request(
            PatchouliLocalRoutes.TOPIC_LIST_OVERVIEWS, "all", belong_to=workspace
        )
        pool = [
            s.overview.topic.topic_id
            for s in await services.topics.list_active_topics(identity_scope=MAIN)
        ]
        await _submit(services.submissions, "A4", a)
        changed, cursor = await bus.request(
            PatchouliLocalRoutes.TOPIC_LIST_OVERVIEWS,
            "changed",
            belong_to=workspace,
            after_interaction_id=end,
        )
        await _submit(services.submissions, "A5", a)
        turns = await read_topic_interactions(bus, ((a, 2, 4),), belong_to=workspace)
        measures = await read_topic_interactions(
            bus, ((a, 2, 4),), belong_to=workspace, view="measure"
        )

    assert libraries == (workspace,)
    assert {o.topic.topic_id: o.interaction_count for o in checked}[a] == 3
    assert end == "A3"
    assert ([(o.topic.topic_id, o.interaction_count) for o in changed], cursor) == ([(a, 4)], "A4")
    assert [turn.interaction.interaction_id for turn in turns] == ["A2", "A3", "A4"]
    assert [(m.position, m.received_at) for m in measures] == [
        (t.position, t.received_at) for t in turns
    ]
    assert a not in pool


@pytest.mark.asyncio
async def test_measures_are_read_only_in_the_given_workspace(tmp_path):
    """计量与原文一样按给出的 Workspace 读取：另一个 Workspace 中没有这个话题。"""
    async with open_topic_services(tmp_path / "topics") as services:
        a = await _submit(services.submissions, "A1", NEW_TOPIC)
        own = await read_topic_interactions(
            services.bus, ((a, 1, 1),), belong_to=MAIN.workspace_identity, view="measure"
        )
        with pytest.raises(ResourceNotFoundError):
            await read_topic_interactions(
                services.bus, ((a, 1, 1),), belong_to=ISOLATED.workspace_identity, view="measure"
            )

    assert [m.position for m in own] == [1]


class _NamingWriter:
    """数次数的命名写作者。"""

    def __init__(self) -> None:
        self.calls = 0
        self.called = asyncio.Event()

    async def write_name(self, _turns):
        self.calls += 1
        self.called.set()
        return "标题", "摘要"


@pytest.mark.asyncio
async def test_a_submission_that_stops_waiting_is_written_and_a_refused_one_is_not(tmp_path):
    """话题线程被占住、名额为二：第一轮交出后等待到期，第二轮没有名额被拒。放行之后第一轮照常写成、建题
    与命名各一次，原样重交只核对；第二轮没有归属。关闭之后没有遗留任务，目录可以重新打开。"""
    root, sink, writer = tmp_path / "topics", RecordingRuntimeEventSink(), _NamingWriter()
    started, release = threading.Event(), threading.Event()

    def hold():
        started.set()
        assert release.wait(5)

    async def submit(interaction_id: str, *, timeout_seconds: float | None = None):
        return await services.submissions.submit_interaction(
            identity_scope=MAIN,
            interaction=make_interaction(interaction_id, "比较两套方案", "回答"),
            target_topic_id=NEW_TOPIC,
            origin="workspace_port",
            timeout_seconds=timeout_seconds,
        )

    async with open_topic_services(
        root, operation_limit=2, topic_writer=writer, runtime_events=RuntimeEventPublisher(sink)
    ) as services:
        held = asyncio.create_task(services.runtime.run(hold))
        await asyncio.to_thread(started.wait, 5)
        with pytest.raises(InteractionApplyUnavailableError) as expired:
            await submit("I1", timeout_seconds=0.01)
        with pytest.raises(InteractionAdmissionUnavailableError) as refused:
            await submit("I2")
        release.set()
        await held
        await asyncio.wait_for(writer.called.wait(), 5)
        resent = await submit("I1")
        refused_topic = await services.topics.topic_of_interaction(
            identity_scope=MAIN, interaction_id="I2"
        )
    left = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
    async with open_topic_services(root) as services:
        [listed] = await services.topics.list_active_topics(identity_scope=MAIN)

    assert expired.value.details["reason"] == "wait_timeout"
    assert refused.value.details["reason"] == "capacity_rejected"
    assert (resent.appended, resent.new_topic, refused_topic) == (False, False, None)
    assert [e.topic_id for e in sink.events if e.event_type == "topic.created"] == [resent.topic_id]
    assert writer.calls == 1
    assert left == []
    assert (listed.overview.topic.topic_id, listed.overview.interaction_count) == (
        resent.topic_id,
        1,
    )
