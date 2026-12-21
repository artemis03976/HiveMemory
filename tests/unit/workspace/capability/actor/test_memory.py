"""actor Memory 能力入口的读取授权与引用、读当前话题时确定话题、RUN 与 UPDATE 不读话题、检索命中
副作用测试。"""

from uuid import uuid4

import pytest
import pytest_asyncio

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.core.access import WorkspaceOperation
from hivememory.core.errors import ResourceNotFoundError
from hivememory.core.models import (
    ActorIdentity,
    IndexLayer,
    MemoryAtom,
    MemoryType,
    PayloadLayer,
    ReferenceResolution,
)
from hivememory.core.protocol.models import RetrievalRequest
from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.patchouli.contracts.errors import TopicBusyError
from hivememory.workspace.capability.actor.memory import ActorMemoryService
from hivememory.workspace.contracts import (
    ResolveReferencesRequest,
    ResolveRunTargetRequest,
    RetrieveRequest,
    SubmitUpdateIntentRequest,
)
from tests.helpers.memory import make_memory_metadata
from tests.helpers.workspace import (
    make_access_composition,
    make_actor_access_record,
    make_workspace_identity,
    make_write_intent_registry,
)


def _make_memory_atom(title: str = "Test", user_id: str = "u1") -> MemoryAtom:
    return MemoryAtom(
        id=uuid4(),
        meta=make_memory_metadata(source_agent_id="a1", user_id=user_id),
        index=IndexLayer(
            title=title,
            summary="A test memory summary",
            tags=["test"],
            memory_type=MemoryType.FACT,
        ),
        payload=PayloadLayer(content="test content"),
    )


class _StaticReader:
    """读取器替身：每次检索按序交付给定的结果。"""

    # 能力层经读取视图取得写入意图登记；本替身不登记意图。
    intents = make_write_intent_registry()

    def __init__(self, *results: list[MemoryAtom]) -> None:
        self._results = list(results)

    async def search(self, request, *, scope):
        return self._results.pop(0)


class TestActorMemoryService:
    """actor 读取授权与正式引用交付行为。"""

    @pytest.fixture
    def workspace(self):
        """actor 入口的目标 workspace（等于工作 actor 的驻留 workspace）。"""
        return make_workspace_identity(owner_user_id="u1", workspace_id="main_workspace")

    @pytest.fixture
    def composition(self, workspace):
        # actor 操作授权在本层执行：用真实组合为 (u1, test_agent) 认证工作 actor。
        return make_access_composition(
            [make_actor_access_record(owner_user_id="u1", agent_id="test_agent")],
            default_workspace=workspace,
        )

    @pytest.fixture
    def global_bus(self):
        """真实总线不挂载 backing，授权被绕过时即暴露为资源不可达。"""
        return GlobalSystemBus()

    @pytest_asyncio.fixture
    async def actor(self, composition):
        """actor 入口的工作 actor（经真实网关两阶段认证）。"""
        return await composition.authenticate(agent_id="test_agent", user_id="u1")

    @pytest.mark.asyncio
    async def test_retrieve_builds_backing_request_from_authorized_scope(
        self, global_bus, workspace, composition, actor
    ):
        """检索请求由能力层用授权返回的可信 scope 构造，身份不进入调用方输入。

        调用方只提交检索参数（semantic_query/keywords 原样进入请求），
        传给 backing 读取器的 ``RetrievalRequest.identity_scope`` 与调用
        scope 都等于操作授权者组装的可信 scope。
        """
        captured: dict[str, object] = {}

        class CapturingReader:
            """捕获能力层构造的检索请求与调用 scope 的替身读取器。"""

            # 能力层经读取视图取得写入意图登记；本测试不登记意图。
            intents = make_write_intent_registry()

            async def search(self, request, *, scope):
                captured["request"] = request
                captured["scope"] = scope
                return [_make_memory_atom(title="Hit")]

        expected_scope = composition.authorizer.authorize_agent(
            actor, WorkspaceOperation.MEMORY_SEARCH, workspace
        )
        service = ActorMemoryService(
            global_bus=global_bus,
            operation_authorizer=composition.authorizer,
            memory_reader=CapturingReader(),
            threads=composition.threads,
        )

        result = await service.retrieve(
            RetrieveRequest(semantic_query="q", keywords=("keyword",)), actor=actor
        )

        assert [atom.index.title for atom in result] == ["Hit"]
        request = captured["request"]
        assert isinstance(request, RetrievalRequest)
        # 调用方检索参数原样进入请求
        assert request.semantic_query == "q"
        assert request.keywords == ["keyword"]
        # identity_scope 不是调用方输入：等于操作授权者组装的可信 scope
        # （已认证 actor + 目标 workspace）
        assert request.identity_scope == expected_scope
        assert request.identity_scope.actor_identity == ActorIdentity(
            user_id="u1", agent_id="test_agent"
        )
        assert request.identity_scope.workspace_identity == workspace
        assert captured["scope"] == expected_scope

    @pytest.mark.asyncio
    async def test_retrieve_records_hits_for_delivered_memories_at_search_time(
        self, global_bus, workspace, composition, actor
    ):
        """检索即为交付的这一批记忆记录命中，scope 来自操作授权、来源是检索；没有结果时不记录。"""
        hits = []

        async def record_hits(memory_ids, *, identity_scope, source):
            hits.append((tuple(memory_ids), identity_scope, source))

        global_bus.register(PatchouliRoutes.RECORD_RETRIEVAL_HITS, record_hits)
        delivered = [_make_memory_atom(title="A"), _make_memory_atom(title="B")]
        service = ActorMemoryService(
            global_bus=global_bus,
            operation_authorizer=composition.authorizer,
            memory_reader=_StaticReader(delivered, []),
            threads=composition.threads,
        )

        await service.retrieve(RetrieveRequest(semantic_query="q"), actor=actor)
        await service.retrieve(RetrieveRequest(semantic_query="无结果"), actor=actor)

        expected_scope = composition.authorizer.authorize_agent(
            actor, WorkspaceOperation.MEMORY_SEARCH, workspace
        )
        assert hits == [
            ((delivered[0].id, delivered[1].id), expected_scope, "workspace.search"),
        ]

    @pytest.mark.asyncio
    async def test_retrieve_hit_failure_keeps_search_results(self, global_bus, composition, actor):
        """命中记录是尽力而为的生命周期信号：记录失败只记日志，检索结果照常交付。"""

        async def failing_hits(memory_ids, *, identity_scope, source):
            raise RuntimeError("lifecycle unavailable")

        global_bus.register(PatchouliRoutes.RECORD_RETRIEVAL_HITS, failing_hits)
        delivered = [_make_memory_atom(title="A")]
        service = ActorMemoryService(
            global_bus=global_bus,
            operation_authorizer=composition.authorizer,
            memory_reader=_StaticReader(delivered),
            threads=composition.threads,
        )

        result = await service.retrieve(RetrieveRequest(semantic_query="q"), actor=actor)

        assert [atom.id for atom in result] == [delivered[0].id]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("operation", "cited"), [("run", False), ("read", True)])
    async def test_only_read_records_citation_for_delivered_memory(
        self, composition, actor, operation, cited
    ):
        """READ 为交付的正式记忆记录引用；RUN 照样解析出这条记忆，但记忆都不可运行、不算一次使用。"""
        citations = []
        atom = _make_memory_atom()

        class CitationBus:
            """只捕获库侧引用 RPC 的公开副作用。"""

            async def request(self, route, *, memory_id, identity_scope, source):
                citations.append(memory_id)

        class ReferenceReader:
            """把任何 alias 解析为同一条正式原子。"""

            intents = make_write_intent_registry()

            async def resolve_references(self, aliases, *, scope):
                return [ReferenceResolution(kind="atom", requested_alias=aliases[0], atom=atom)]

        service = ActorMemoryService(
            global_bus=CitationBus(),
            operation_authorizer=composition.authorizer,
            memory_reader=ReferenceReader(),
            threads=composition.threads,
        )

        if operation == "run":
            result = await service.resolve_run_target(ResolveRunTargetRequest("tool"), actor=actor)
        else:
            (result,) = await service.resolve_references(
                ResolveReferencesRequest(("tool",)), actor=actor
            )

        assert result.atom is atom
        assert citations == ([atom.id] if cited else [])

    @pytest.mark.asyncio
    async def test_reference_status_outside_formal_delivery_does_not_record_citation(
        self, composition, workspace, actor
    ):
        """只为正式交付记录引用，其他状态即使带有原子也不能引用。

        非 atom/redirect 状态在同一 kind 判断处跳过，取带原子的 pending 代表，
        防止退化为只按原子存在与否记录引用。
        """
        kind = "pending"
        citations = []

        class CitationBus:
            """只捕获库侧引用 RPC 的公开副作用，不模拟能力层的分支。"""

            async def request(self, route, *, memory_id, identity_scope, source):
                citations.append((route, memory_id, identity_scope, source))

        class ReferenceReader:
            """隔离读取视图，仅提供能力层所需的中立解析结果。"""

            def __init__(self):
                self.intents = make_write_intent_registry()

            async def resolve_references(self, aliases, *, scope):
                return [
                    ReferenceResolution(
                        kind=kind, requested_alias=aliases[0], atom=_make_memory_atom()
                    )
                ]

        service = ActorMemoryService(
            global_bus=CitationBus(),
            operation_authorizer=composition.authorizer,
            memory_reader=ReferenceReader(),
            threads=composition.threads,
        )

        (result,) = await service.resolve_references(
            ResolveReferencesRequest(("draft",)), actor=actor
        )

        assert (result.requested_alias, result.kind) == ("draft", kind)
        assert citations == []


class _RecordingReader:
    """读取视图替身：记录交来的引用，逐项按 not_found 交付。"""

    intents = make_write_intent_registry()

    def __init__(self) -> None:
        self.requests: list[list[str]] = []

    async def resolve_references(self, aliases, *, scope):
        self.requests.append(list(aliases))
        return [ReferenceResolution(kind="not_found", requested_alias=alias) for alias in aliases]


class _CountingDispatchTopic:
    """请求级入口给出的确定话题回调：返回固定话题，或抛出给定的错误；记录调用次数。"""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls = 0

    async def __call__(self) -> str:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return "t1"


class TestCurrentTopicRead:
    """读取中的 ``topic:current``：按需为这一轮确定话题，换成真实句柄再解析。"""

    @pytest_asyncio.fixture
    async def actor(self):
        composition = make_access_composition(
            [make_actor_access_record(owner_user_id="u1", agent_id="test_agent")]
        )
        actor = await composition.authenticate(agent_id="test_agent", user_id="u1")
        return composition, actor

    def _service(self, composition, reader) -> ActorMemoryService:
        return ActorMemoryService(
            global_bus=GlobalSystemBus(),
            operation_authorizer=composition.authorizer,
            memory_reader=reader,
            threads=composition.threads,
        )

    @pytest.mark.asyncio
    async def test_current_topic_is_determined_once_and_read_by_its_real_handle(self, actor):
        """同一次读取中出现几次 ``topic:current`` 都只确定一次话题；其余引用的顺序与重复项不变。"""
        composition, working_actor = actor
        reader = _RecordingReader()
        dispatch_topic = _CountingDispatchTopic()

        await self._service(composition, reader).resolve_references(
            ResolveReferencesRequest(("topic:current", "base", "topic:current")),
            actor=working_actor,
            dispatch_topic=dispatch_topic,
        )

        assert dispatch_topic.calls == 1
        assert reader.requests == [["topic:t1", "base", "topic:t1"]]

    @pytest.mark.asyncio
    async def test_read_without_current_topic_never_determines_a_topic(self, actor):
        """引用中没有 ``topic:current`` 时，即使给出回调也不调用，读取不确定话题。"""
        composition, working_actor = actor
        reader = _RecordingReader()
        dispatch_topic = _CountingDispatchTopic()

        await self._service(composition, reader).resolve_references(
            ResolveReferencesRequest(("base", "topic:t1")),
            actor=working_actor,
            dispatch_topic=dispatch_topic,
        )

        assert dispatch_topic.calls == 0
        assert reader.requests == [["base", "topic:t1"]]

    @pytest.mark.asyncio
    async def test_failed_topic_determination_fails_the_whole_read(self, actor):
        """确定话题失败（如话题正忙）时整次读取以同一个错误失败，其余引用也不解析。"""
        composition, working_actor = actor
        reader = _RecordingReader()
        dispatch_topic = _CountingDispatchTopic(error=TopicBusyError("话题被占用"))

        with pytest.raises(TopicBusyError):
            await self._service(composition, reader).resolve_references(
                ResolveReferencesRequest(("topic:current", "base")),
                actor=working_actor,
                dispatch_topic=dispatch_topic,
            )

        assert reader.requests == []


class TestTopicTargetsOutsideRead:
    """话题只能由 READ 读取：RUN 与 UPDATE 授权之后识别话题目标，不进入读取视图。"""

    @pytest_asyncio.fixture
    async def actor(self):
        composition = make_access_composition(
            [make_actor_access_record(owner_user_id="u1", agent_id="test_agent")]
        )
        actor = await composition.authenticate(agent_id="test_agent", user_id="u1")
        return composition, actor

    def _service(self, composition, reader) -> ActorMemoryService:
        return ActorMemoryService(
            global_bus=GlobalSystemBus(),
            operation_authorizer=composition.authorizer,
            memory_reader=reader,
            threads=composition.threads,
        )

    @pytest.mark.asyncio
    async def test_run_target_that_is_a_topic_is_answered_without_reading_it(self, actor):
        """RUN 的话题目标只交回不带话题的 ``topic`` 结果，供运行时说明话题不能运行。"""
        composition, working_actor = actor
        reader = _RecordingReader()

        result = await self._service(composition, reader).resolve_run_target(
            ResolveRunTargetRequest(alias="topic:t1#browse:1-5"), actor=working_actor
        )

        assert (result.kind, result.requested_alias, result.topic) == (
            "topic",
            "topic:t1#browse:1-5",
            None,
        )
        assert reader.requests == []

    @pytest.mark.asyncio
    async def test_update_based_on_a_topic_is_not_found_without_reading_or_placing(self, actor):
        """话题不能作为更新的基础：按基础不存在拒绝，不读话题，也不为这一轮确定话题。"""
        composition, working_actor = actor
        reader = _RecordingReader()
        dispatch_topic = _CountingDispatchTopic()

        with pytest.raises(ResourceNotFoundError):
            await self._service(composition, reader).submit_update_intent(
                SubmitUpdateIntentRequest(base_alias="topic:t1", instruction="改一改"),
                actor=working_actor,
                dispatch_topic=dispatch_topic,
            )

        assert reader.requests == []
        assert dispatch_topic.calls == 0
