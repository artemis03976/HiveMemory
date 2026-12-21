"""MemoryReader（workspace memory read 能力）的单元测试。

被测对象：L1 命中不回源且逐次授权、L2 冷读受 Workspace 代次守护（代次变化
拒绝旧值回填与成功返回）、归属纵深防御、不写负缓存、alias 批读的顺序与
去重、语义检索的协作预热，以及关闭语义；话题读取目标按形态分派到话题读取，读不到为
已过期，写法不对、旧的进展条目句柄与不在话题中的轮次或事件为 not_found，只有打开允许没有
材料的空话题。backing 以内存替身实现（被测单元边界之外的 Patchouli），按 backing 契约只返回当前
Actor 可读的原子与 scope 的 Workspace 中的话题。

resolver 与 backing 位于授权点以下：只流动
授权点组装的可信 ``IdentityScope``，不接收工作 actor。
"""

from __future__ import annotations

from collections.abc import Callable
from uuid import UUID, uuid4

import pytest

from hivememory.core.errors import ResourceUnavailableError
from hivememory.core.memory_access import memory_is_readable
from hivememory.core.models import (
    IdentityScope,
    IndexLayer,
    MemoryAtom,
    MemoryType,
    PayloadLayer,
    PendingAtomResolution,
    PendingAtomSettlement,
    TopicReading,
    TopicReadTarget,
    TurnEvent,
    UpdateFocus,
    WorkspaceIdentity,
    WriteFocus,
)
from hivememory.core.protocol.models import RetrievalRequest
from hivememory.workspace.cache.atom import AtomCache
from hivememory.workspace.cache.epoch import WorkspaceEpochs
from hivememory.workspace.resolution.guard import ColdReadGuard
from hivememory.workspace.resolution.memory import MemoryReader
from tests.helpers.memory import make_memory_metadata
from tests.helpers.sessions import make_interaction
from tests.helpers.topics import make_topic_reading
from tests.helpers.workspace import make_identity_scope, make_write_intent_registry

A1 = make_identity_scope(user_id="u1", agent_id="a1")
A2 = make_identity_scope(user_id="u1", agent_id="a2")
MAIN = A1.workspace_identity


def _atom(
    alias: str,
    *,
    content: str = "content",
    workspace_id: str = "main_workspace",
    private_to: str | None = None,
) -> MemoryAtom:
    return MemoryAtom(
        id=uuid4(),
        meta=make_memory_metadata(
            source_agent_id=private_to or "a1",
            user_id="u1",
            workspace_id=workspace_id,
            visibility="PRIVATE" if private_to else "PUBLIC",
        ),
        index=IndexLayer(
            title="Resolver memory",
            summary="Memory used to verify resolver behavior.",
            memory_type=MemoryType.FACT,
            alias=alias,
        ),
        payload=PayloadLayer(content=content),
    )


class _FakeBacking:
    """内存版 Patchouli backing：按 Workspace 存储，只返回当前 Actor 可读的原子。

    ``on_fetch`` 在每次冷读返回前执行，用于模拟读取期间发生的并发变更。
    """

    def __init__(self) -> None:
        self.atoms: dict[tuple[WorkspaceIdentity, UUID], MemoryAtom] = {}
        self.topic_readings: dict[TopicReadTarget, TopicReading] = {}
        self.topic_reads: list[TopicReadTarget] = []
        self.search_results: list[MemoryAtom] = []
        self.calls = 0
        self.on_fetch: Callable[[], None] | None = None

    def store(self, atom: MemoryAtom) -> MemoryAtom:
        self.atoms[(atom.workspace_identity, atom.id)] = atom
        return atom

    def remove(self, atom: MemoryAtom) -> None:
        self.atoms.pop((atom.workspace_identity, atom.id), None)

    def _visible(self, atom: MemoryAtom, scope: IdentityScope) -> bool:
        return memory_is_readable(
            atom,
            workspace_identity=scope.workspace_identity,
            actor_identity=scope.actor_identity,
        )

    def _fetched(self) -> None:
        self.calls += 1
        if self.on_fetch is not None:
            self.on_fetch()

    async def read(self, memory_id, *, scope):
        atom = self.atoms.get((scope.workspace_identity, memory_id))
        result = atom.model_copy(deep=True) if atom and self._visible(atom, scope) else None
        self._fetched()
        return result

    async def retrieve_by_aliases(self, aliases, *, scope):
        found = [
            atom.model_copy(deep=True)
            for atom in self.atoms.values()
            if atom.index.alias in aliases and self._visible(atom, scope)
        ]
        self._fetched()
        return found

    async def retrieve(self, request):
        results = [atom.model_copy(deep=True) for atom in self.search_results]
        self._fetched()
        return results

    def add_reading(self, reading: TopicReading) -> TopicReading:
        self.topic_readings[reading.target] = reading
        return reading

    async def read_topic_history(self, target, *, scope):
        self.topic_reads.append(target)
        reading = self.topic_readings.get(target)
        if reading is None or reading.overview.topic.workspace_identity != scope.workspace_identity:
            return None
        return reading

    async def get_agent_profile(self, agent_alias):  # pragma: no cover
        raise AssertionError("alias resolver 不读取 Profile")


def _resolver(backing: _FakeBacking) -> tuple[MemoryReader, WorkspaceEpochs, ColdReadGuard]:
    epochs = WorkspaceEpochs()
    guard = ColdReadGuard(epochs, max_stale_retries=2)
    resolver = MemoryReader(
        cache=AtomCache(capacity=16),
        guard=guard,
        backing=backing,
        intents=make_write_intent_registry(),
    )
    return resolver, epochs, guard


@pytest.mark.asyncio
async def test_valid_hit_is_served_without_reaching_backing():
    """冷读回填后再次读取直接命中：即使存储侧已无该原子，也不回源查询。"""
    backing = _FakeBacking()
    atom = backing.store(_atom("fact_hit", content="cached"))
    resolver, _, _ = _resolver(backing)
    await resolver.read(atom.id, scope=A1)
    backing.remove(atom)

    again = await resolver.read(atom.id, scope=A1)

    assert (again.payload.content, backing.calls) == ("cached", 1)


@pytest.mark.asyncio
async def test_shared_entry_is_authorized_per_actor_without_cold_read():
    """共享条目按原子 policy 对每个 Actor 分别授权；拒绝结果不触发冷读、不污染他人。"""
    backing = _FakeBacking()
    private = backing.store(_atom("fact_private", private_to="a2"))
    resolver, _, _ = _resolver(backing)
    await resolver.read(private.id, scope=A2)

    denied = await resolver.read(private.id, scope=A1)
    allowed = await resolver.read(private.id, scope=A2)

    assert denied is None
    assert allowed.id == private.id
    assert backing.calls == 1


@pytest.mark.asyncio
async def test_stale_cold_read_is_retried_and_only_current_value_is_cached():
    """冷读期间 Workspace 代次变化：旧值既不返回也不回填，重读取得当前值。

    捕获 epoch 守护缺失、并发变更前的旧原子晚到后覆盖缓存的缺陷。
    """
    backing = _FakeBacking()
    atom = backing.store(_atom("fact_race", content="v1"))
    resolver, epochs, _ = _resolver(backing)

    def concurrent_update() -> None:
        # 仅第一次冷读期间发生并发提交：内容推进到 v2 且失效推进代次。
        backing.on_fetch = None
        updated = atom.model_copy(deep=True)
        updated.payload.content = "v2"
        backing.store(updated)
        epochs.advance(MAIN)

    backing.on_fetch = concurrent_update
    result = await resolver.read(atom.id, scope=A1)
    backing.remove(atom)
    cached = await resolver.read(atom.id, scope=A1)

    assert (result.payload.content, cached.payload.content) == ("v2", "v2")


@pytest.mark.asyncio
async def test_persistent_concurrent_changes_fail_explicitly_without_caching():
    """代次在每次冷读期间都变化：重试耗尽后显式失败，且不留下缓存条目。"""
    backing = _FakeBacking()
    atom = backing.store(_atom("fact_busy"))
    resolver, epochs, _ = _resolver(backing)
    backing.on_fetch = lambda: epochs.advance(MAIN)

    with pytest.raises(ResourceUnavailableError) as exc_info:
        await resolver.read(atom.id, scope=A1)

    assert exc_info.value.details["reason"] == "stale_read_retry_exhausted"
    backing.on_fetch = None
    await resolver.read(atom.id, scope=A1)
    assert backing.calls == 4  # 3 次被拒的冷读 + 1 次未命中缓存的冷读


@pytest.mark.asyncio
async def test_backing_atom_from_another_workspace_is_neither_delivered_nor_cached():
    """纵深防御：backing 返回越界原子时不交付、不回填。"""
    backing = _FakeBacking()
    foreign = _atom("fact_foreign", workspace_id="other_workspace")

    async def leaky_retrieve_by_aliases(aliases, *, scope):
        backing.calls += 1
        return [foreign]

    backing.retrieve_by_aliases = leaky_retrieve_by_aliases  # type: ignore[method-assign]
    resolver, _, _ = _resolver(backing)

    first = await resolver.resolve_aliases(["fact_foreign"], scope=A1)
    second = await resolver.resolve_aliases(["fact_foreign"], scope=A1)

    assert (first, second, backing.calls) == ([], [], 2)


@pytest.mark.asyncio
async def test_cold_read_rechecks_policy_when_backing_returns_restricted_atom():
    """纵深防御：backing 冷读未按 policy 过滤时，交付前仍拒绝当前 Actor 不可读的原子。

    拒绝只针对当前 Actor，不能把原子当作不存在：policy 允许的 Actor 照常取得。
    """
    backing = _FakeBacking()
    private = _atom("fact_leaked", private_to="a2")

    async def leaky_read(memory_id, *, scope):
        backing.calls += 1
        return private.model_copy(deep=True)

    backing.read = leaky_read  # type: ignore[method-assign]
    resolver, _, _ = _resolver(backing)

    denied = await resolver.read(private.id, scope=A1)
    allowed = await resolver.read(private.id, scope=A2)

    assert denied is None
    assert allowed.id == private.id


@pytest.mark.asyncio
async def test_missing_result_is_not_negatively_cached():
    """缺失/不可见结果不写负缓存：资源随后出现时下一次读取可取得。"""
    backing = _FakeBacking()
    resolver, _, _ = _resolver(backing)
    atom = _atom("fact_late")

    assert await resolver.read(atom.id, scope=A1) is None
    backing.store(atom)

    assert (await resolver.read(atom.id, scope=A1)).id == atom.id


@pytest.mark.asyncio
async def test_alias_batch_keeps_request_order_and_cold_reads_only_misses():
    """alias 批读按请求顺序去重交付，缓存命中与冷读结果合并，缺失项不出现。"""
    backing = _FakeBacking()
    first = backing.store(_atom("fact_a"))
    second = backing.store(_atom("fact_b"))
    third = backing.store(_atom("fact_c"))
    resolver, _, _ = _resolver(backing)
    await resolver.resolve_aliases(["fact_c"], scope=A1)
    requested: list[list[str]] = []
    original = backing.retrieve_by_aliases

    async def recording_retrieve(aliases, *, scope):
        requested.append(list(aliases))
        return await original(aliases, scope=scope)

    backing.retrieve_by_aliases = recording_retrieve  # type: ignore[method-assign]

    result = await resolver.resolve_aliases(
        ["fact_c", "fact_a", "  fact_a ", "", "fact_b", "fact_missing"],
        scope=A1,
    )

    assert [atom.id for atom in result] == [third.id, first.id, second.id]
    assert requested == [["fact_a", "fact_b", "fact_missing"]]


@pytest.mark.asyncio
async def test_search_warms_cache_for_subsequent_reads():
    """语义检索结果协作预热 AtomCache，随后按 UUID 读取直接命中。"""
    backing = _FakeBacking()
    atom = _atom("fact_found")
    backing.search_results = [atom]
    resolver, _, _ = _resolver(backing)
    request = RetrievalRequest(semantic_query="found", identity_scope=A1)

    found = await resolver.search(request, scope=A1)
    cached = await resolver.read(atom.id, scope=A1)

    assert ([item.id for item in found], cached.id, backing.calls) == ([atom.id], atom.id, 1)


@pytest.mark.asyncio
async def test_search_during_workspace_change_returns_results_without_warming():
    """检索期间代次变化：结果照常返回（检索不依赖缓存），但不预热共享缓存。"""
    backing = _FakeBacking()
    atom = _atom("fact_found")
    backing.search_results = [atom]
    resolver, epochs, _ = _resolver(backing)
    backing.on_fetch = lambda: epochs.advance(MAIN)
    request = RetrievalRequest(semantic_query="found", identity_scope=A1)

    found = await resolver.search(request, scope=A1)
    backing.on_fetch = None
    after = await resolver.read(atom.id, scope=A1)

    assert [item.id for item in found] == [atom.id]
    assert after is None  # 未预热：backing 点读存储中没有该原子


@pytest.mark.asyncio
async def test_closed_resolver_rejects_new_reads_explicitly():
    """关闭后新读显式失败，不以缓存残留或空结果伪装成功。"""
    backing = _FakeBacking()
    atom = backing.store(_atom("fact_closed"))
    resolver, _, guard = _resolver(backing)
    await resolver.read(atom.id, scope=A1)

    guard.close()

    with pytest.raises(ResourceUnavailableError) as exc_info:
        await resolver.read(atom.id, scope=A1)
    assert exc_info.value.details["reason"] == "workspace_read_view_closed"


@pytest.mark.asyncio
async def test_read_in_flight_at_close_returns_result_without_backfill():
    """关闭时在途的冷读把结果交还原调用方，但不再回填缓存。"""
    backing = _FakeBacking()
    atom = backing.store(_atom("fact_inflight"))
    epochs = WorkspaceEpochs()
    guard = ColdReadGuard(epochs)
    cache = AtomCache(capacity=16)
    resolver = MemoryReader(
        cache=cache, guard=guard, backing=backing, intents=make_write_intent_registry()
    )
    backing.on_fetch = guard.close

    result = await resolver.read(atom.id, scope=A1)

    assert (result.id, cache.size) == (atom.id, 0)


def _pending(resolver: MemoryReader, process_id: str = "writer_process"):
    """在 resolver 持有的共享登记中创建 WRITE 意图。"""
    return resolver.intents.register_write(
        WriteFocus(content="shared pending content"),
        belong_to=MAIN,
        from_actor=A1.actor_identity,
        process_id=process_id,
        thread_id="main",
    )


@pytest.mark.asyncio
async def test_reference_read_preserves_order_duplicates_and_workspace_visibility():
    """L0 同 Workspace 可回读，逐项结果保留重复项与缺失项。

    其他 Workspace 的句柄与登记中没有的句柄一样按已过期交付，不透露它是否存在。
    """
    backing = _FakeBacking()
    resolver, _, _ = _resolver(backing)
    pending = _pending(resolver)
    foreign = make_identity_scope(user_id="u1", workspace_id="other_workspace")

    own = await resolver.resolve_references(
        [pending.pending_alias, "missing", pending.pending_alias], scope=A2
    )
    denied = await resolver.resolve_references([pending.pending_alias], scope=foreign)

    assert [result.kind for result in own] == ["pending", "not_found", "pending"]
    assert own[0].pending.focus.content == "shared pending content"
    assert (denied[0].kind, denied[0].pending) == ("expired", None)
    own[0].pending.focus = WriteFocus(content="caller changed")
    assert own[2].pending.focus.content == "shared pending content"


@pytest.mark.asyncio
async def test_unknown_write_handle_resolves_expired_unless_a_memory_owns_the_alias():
    """登记中没有的 draft_/rev_ 句柄按已过期交付；手动命名为同前缀的正式记忆照常读到，
    其他找不到的 alias 仍是 not_found。"""
    backing = _FakeBacking()
    backing.store(_atom("draft_notes"))
    resolver, _, _ = _resolver(backing)

    results = await resolver.resolve_references(
        ["draft_gone_1a2b", "rev_fact_api_1a2b", "draft_notes", "fact_missing"], scope=A2
    )

    assert [result.kind for result in results] == ["expired", "expired", "atom", "not_found"]


@pytest.mark.asyncio
@pytest.mark.parametrize("private_to", [None, "a1"])
async def test_settled_reference_redirect_authorizes_and_redacts_nested_target(private_to):
    """redirect 逐次校验 canonical policy，不可读时顶层与嵌套引用均被清空。"""
    backing = _FakeBacking()
    atom = backing.store(_atom("canonical", private_to=private_to))
    resolver, _, _ = _resolver(backing)
    pending = _pending(resolver)
    await resolver.intents.on_settled(
        settlement=PendingAtomSettlement(
            pending_alias=pending.pending_alias,
            intent_id=pending.intent_id,
            resolution=PendingAtomResolution.CREATED,
            canonical_alias="canonical",
            canonical_uuid=str(atom.id),
        )
    )

    result = (await resolver.resolve_references([pending.pending_alias], scope=A2))[0]

    assert result.kind == "redirect"
    expected_alias = None if private_to else "canonical"
    expected_uuid = None if private_to else str(atom.id)
    assert (result.canonical_alias, result.canonical_uuid) == (expected_alias, expected_uuid)
    assert (result.settlement.canonical_alias, result.settlement.canonical_uuid) == (
        expected_alias,
        expected_uuid,
    )
    assert (result.pending is None) == (private_to is not None)
    assert (result.atom.id if result.atom else None) == (None if private_to else atom.id)
    # 拒绝视图的脱敏不能污染登记，原发起者随后仍能看到合法目标。
    owner = (await resolver.resolve_references([pending.pending_alias], scope=A1))[0]
    assert (owner.atom.id, owner.canonical_uuid) == (atom.id, str(atom.id))


@pytest.mark.asyncio
async def test_reference_results_cover_terminal_states_and_canonical_atom():
    """状态投影区分 discarded、failed 与 atom，取消按不存在交付。"""
    backing = _FakeBacking()
    atom = backing.store(_atom("canonical"))
    resolver, _, _ = _resolver(backing)
    discarded = _pending(resolver)
    failed = _pending(resolver)
    cancelled = _pending(resolver)
    await resolver.intents.on_settled(
        settlement=PendingAtomSettlement(
            pending_alias=discarded.pending_alias,
            intent_id=discarded.intent_id,
            resolution=PendingAtomResolution.DISCARDED,
        )
    )
    await resolver.intents.on_failed(pending_alias=failed.pending_alias, intent_id=failed.intent_id)
    await resolver.intents.on_cancelled(
        pending_alias=cancelled.pending_alias, intent_id=cancelled.intent_id
    )

    results = await resolver.resolve_references(
        [discarded.pending_alias, failed.pending_alias, cancelled.pending_alias, "canonical"],
        scope=A2,
    )

    assert [result.kind for result in results] == ["discarded", "failed", "not_found", "atom"]
    results[-1].atom.payload.content = "caller changed"
    assert (await resolver.resolve_references(["canonical"], scope=A2))[0].atom.id == atom.id
    assert (await resolver.resolve_references(["canonical"], scope=A2))[
        0
    ].atom.payload.content == "content"


def _update_by_a1(resolver: MemoryReader, base: MemoryAtom):
    """a1 对基础原子登记 UPDATE；focus 含修改内容与基础坐标。"""
    return resolver.intents.register_update(
        UpdateFocus(
            base_alias=base.index.alias,
            base_uuid=str(base.id),
            base_version=base.meta.version,
            instruction="revise",
            content="secret revision",
        ),
        belong_to=MAIN,
        from_actor=A1.actor_identity,
        process_id="writer_process",
        thread_id="main",
    )


@pytest.mark.asyncio
async def test_update_intent_on_unreadable_base_is_not_found_in_every_state():
    """UPDATE 意图的可见性跟随基础原子：读不到基础的 Actor 在任何状态下都得到
    not_found，拿不到修改内容与基础坐标；能读基础的 Actor 仍得到对应状态。

    基础可读性在按状态投影之前统一检查，取物化中状态代表；各状态的投影由
    终态与 redirect 用例覆盖。
    """
    backing = _FakeBacking()
    base = backing.store(_atom("private_base", content="secret v1", private_to="a1"))
    resolver, _, _ = _resolver(backing)
    pending = _update_by_a1(resolver, base)

    hidden = (await resolver.resolve_references([pending.pending_alias], scope=A2))[0]
    visible = (await resolver.resolve_references([pending.pending_alias], scope=A1))[0]

    assert (hidden.kind, hidden.pending, hidden.settlement, hidden.atom) == (
        "not_found",
        None,
        None,
        None,
    )
    assert (visible.kind, visible.pending.focus.content) == ("pending", "secret revision")


@pytest.mark.asyncio
async def test_update_intent_on_readable_base_stays_visible_to_other_actors():
    """基础对其他 Actor 可读时，UPDATE 意图仍按全 Workspace 回读交付。"""
    backing = _FakeBacking()
    base = backing.store(_atom("public_base"))
    resolver, _, _ = _resolver(backing)
    pending = _update_by_a1(resolver, base)

    result = (await resolver.resolve_references([pending.pending_alias], scope=A2))[0]

    assert (result.kind, result.pending.focus.base_uuid) == ("pending", str(base.id))


@pytest.mark.asyncio
async def test_topic_targets_resolve_to_readings_in_request_order_beside_memories():
    """话题读取目标按形态分派：打开与浏览各得到 backing 读到的话题历史，与记忆混在一次请求里时
    保持顺序，前后空白不影响分派。"""
    backing = _FakeBacking()
    backing.store(_atom("fact_x"))
    turns = [make_interaction("i1"), make_interaction("i2")]
    opened = backing.add_reading(
        make_topic_reading(workspace_identity=MAIN, topic_id="t1", interactions=turns)
    )
    browsed = backing.add_reading(
        make_topic_reading(
            workspace_identity=MAIN, topic_id="t1", interactions=turns[:1], browse=(1, 1)
        )
    )
    resolver, _, _ = _resolver(backing)

    results = await resolver.resolve_references(
        ["topic:t1#browse:1", "fact_x", " topic:t1 "], scope=A2
    )

    assert [(r.kind, r.requested_alias) for r in results] == [
        ("topic", "topic:t1#browse:1"),
        ("atom", "fact_x"),
        ("topic", " topic:t1 "),
    ]
    assert [results[0].topic, results[2].topic] == [browsed, opened]


@pytest.mark.asyncio
async def test_only_opening_reads_a_topic_without_material():
    """空话题可以打开；浏览的轮次或单读的事件不在话题中时 backing 只交回概况，按未命中交付。"""
    backing = _FakeBacking()
    empty = backing.add_reading(make_topic_reading(workspace_identity=MAIN, topic_id="empty"))
    backing.add_reading(
        make_topic_reading(workspace_identity=MAIN, topic_id="t1", count=4, browse=(5, 6))
    )
    event_target = TopicReadTarget(topic_id="t1", mode="raw", first=2, last=2, event=7)
    missing_target = TopicReadTarget(topic_id="t1", mode="raw", first=2, last=2, event=9)
    overview = empty.overview
    found = backing.add_reading(
        TopicReading(
            target=event_target,
            overview=overview,
            event=TurnEvent(kind="assistant_message", sequence=7, content="答"),
        )
    )
    backing.add_reading(TopicReading(target=missing_target, overview=overview))
    resolver, _, _ = _resolver(backing)

    results = await resolver.resolve_references(
        ["topic:empty", "topic:t1#browse:5-6", "topic:t1#raw:2:e7", "topic:t1#raw:2:e9"],
        scope=A2,
    )

    assert [(r.kind, r.topic) for r in results] == [
        ("topic", empty),
        ("not_found", None),
        ("topic", found),
        ("not_found", None),
    ]


@pytest.mark.asyncio
async def test_unreadable_topics_are_expired_and_bad_targets_not_found_without_reading():
    """话题读不到时（不存在、属于别的 Workspace）按已过期交付；写法不对与旧的进展条目句柄是
    not_found，在读取之前识别，不读话题。以 topic: 开头的引用不查正式记忆，即使存量记忆占用了
    这个 alias。"""
    backing = _FakeBacking()
    backing.store(_atom("topic:legacy"))
    other = make_identity_scope(workspace_id="other_workspace").workspace_identity
    backing.add_reading(make_topic_reading(workspace_identity=other, topic_id="foreign"))
    resolver, _, _ = _resolver(backing)

    results = await resolver.resolve_references(
        ["topic:gone", "topic:foreign", "topic:t1#2", "topic:t1#turn:2", "topic:legacy"], scope=A2
    )

    assert [result.kind for result in results] == [
        "expired",
        "expired",
        "not_found",
        "not_found",
        "expired",
    ]
    assert [result.topic for result in results] == [None] * 5
    assert [target.topic_id for target in backing.topic_reads] == ["gone", "foreign", "legacy"]
