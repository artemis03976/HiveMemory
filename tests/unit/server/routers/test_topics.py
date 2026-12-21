"""
Topics 路由单元测试
"""

from unittest.mock import AsyncMock, MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.core.errors import ResourceNotFoundError
from hivememory.core.models import (
    ProgressEntry,
    Topic,
    TopicLastTurn,
    TopicOverview,
    TopicProgressEntry,
    TopicSnapshot,
    TopicTurnExcerpt,
)
from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.patchouli.contracts.errors import TopicBusyError, TopicSettleAdmissionError
from hivememory.patchouli.contracts.topic_management import (
    TopicDeleteResult,
    TopicDetail,
    TopicSettleResult,
)
from hivememory.server.error_handlers import install_error_handlers
from hivememory.server.routers.topics import router
from hivememory.workspace.capability.root.topic import RootTopicService
from tests.helpers.workspace import (
    make_identity_scope,
    make_server_access_overrides,
)


def _create_test_app(
    librarian_core, *, settle_and_retire_topic=None, delete_topic=None, get_topic_detail=None
):
    app = FastAPI()
    install_error_handlers(app)
    app.include_router(router, prefix="/api/v1")

    from hivememory.server import deps

    bus = GlobalSystemBus()
    management = _TopicManagementStub(librarian_core)
    bus.register(PatchouliRoutes.TOPIC_LIST_ACTIVE, management.list_active_topics)
    if settle_and_retire_topic is not None:
        bus.register(PatchouliRoutes.SETTLE_AND_RETIRE_TOPIC, settle_and_retire_topic)
    if delete_topic is not None:
        bus.register(PatchouliRoutes.DELETE_TOPIC, delete_topic)
    if get_topic_detail is not None:
        bus.register(PatchouliRoutes.TOPIC_GET_DETAIL, get_topic_detail)
    # Topic 管理读取与生命周期变更执行 root 授权；服务与访问依赖共享
    # 同一组合的认证网关与操作授权者，工作 actor 才能通过准入与 root 身份校验。
    overrides, composition = make_server_access_overrides()
    service = RootTopicService(
        global_bus=bus,
        operation_authorizer=composition.authorizer,
    )
    app.dependency_overrides[deps.get_root_topic_service] = lambda: service
    app.dependency_overrides.update(overrides)

    return app


class _TopicManagementStub:
    def __init__(self, librarian_core):
        self.librarian_core = librarian_core

    # 对齐 Patchouli 路由当前契约：只接收操作授权者返回的 scope，不接收 access。
    async def list_active_topics(self, *, identity_scope):
        return self.librarian_core.get_active_topics_snapshots(identity_scope.actor_identity)


def _make_snapshot(topic_id="t1", title="Test Topic"):
    return TopicSnapshot(
        last_update=1_700_000_000.0,
        workspace_identity=make_identity_scope(user_id="test_user").workspace_identity,
        topic_id=topic_id,
        topic_title=title,
        last_turn=TopicLastTurn(user="hi", assistant="hello"),
        block_count=3,
        total_tokens=100,
        topic_summary="topic summary",
        model_used="model-a",
        has_unsettled_interactions=True,
        progress_record=(
            TopicProgressEntry(
                text="讨论了发布顺序",
                from_turn_id="turn-1",
                to_turn_id="turn-2",
                to_event_seq=3,
                covered_until=2,
                written_at=1_700_000_100.0,
            ),
            TopicProgressEntry(
                text="定下先发 staging",
                from_turn_id="turn-3",
                to_turn_id="turn-5",
                to_event_seq=1,
                covered_until=5,
                written_at=1_700_000_200.0,
            ),
        ),
        unrecorded_turn_count=1,
        unrecorded_turns=(TopicTurnExcerpt(turn_number=6, user="统计一下", assistant="共 4 次"),),
    )


def _make_detail(*, progress: bool) -> TopicDetail:
    """A 有 3 轮；拿得到进展时第 1 条覆盖第 1～2 轮，未整理的是第 3 轮，否则进展三项都为空值。"""
    topic = Topic(
        topic_id="t1",
        workspace_identity=make_identity_scope(user_id="test_user").workspace_identity,
        created_at=1_699_999_000.0,
        topic_title="发布顺序",
        topic_summary="确定各环境的发布顺序",
    )
    entry = ProgressEntry(
        topic_id="t1",
        entry_number=1,
        text="先发 staging",
        written_at=1_700_000_100.0,
        first_position=1,
        last_position=2,
        from_interaction_id="i1",
        to_interaction_id="i2",
        to_event_seq=4,
    )
    return TopicDetail(
        overview=TopicOverview(
            topic=topic, interaction_count=3, last_received_at=1_700_000_300.0, named=True
        ),
        last_turn=TopicLastTurn(user="再确认一次", assistant="先发 staging，再发生产"),
        model_used=None,
        progress_entries=(entry,) if progress else None,
        unrecorded_turns=(
            (
                TopicTurnExcerpt(
                    turn_number=3, user="再确认一次", assistant="先发 staging，再发生产"
                ),
            )
            if progress
            else None
        ),
    )


class TestTopicsRouter:
    def test_list_topics(self):
        librarian_core = MagicMock()
        librarian_core.get_active_topics_snapshots.return_value = [
            _make_snapshot("t1", "Topic 1"),
            _make_snapshot("t2", "Topic 2"),
        ]

        app = _create_test_app(librarian_core)
        client = TestClient(app)

        response = client.get("/api/v1/topics")
        assert response.status_code == 200
        data = response.json()
        assert len(data["topics"]) == 2
        assert data["topics"][0]["topic_id"] == "t1"
        assert data["topics"][0]["topic_title"] == "Topic 1"
        assert data["topics"][0]["topic_summary"] == "topic summary"
        assert data["topics"][0]["last_turn"] == {"user": "hi", "assistant": "hello"}
        assert data["topics"][0]["block_count"] == 3
        assert data["topics"][0]["total_tokens"] == 100
        assert data["topics"][0]["last_update"] == 1_700_000_000.0
        assert data["topics"][0]["model_used"] == "model-a"
        assert data["topics"][0]["has_unsettled_interactions"] is True
        # 每一条覆盖的轮数是它与上一条的覆盖位置之差。
        assert [
            (entry["text"], entry["from_turn_id"], entry["covered_until"], entry["turn_count"])
            for entry in data["topics"][0]["progress_record"]
        ] == [("讨论了发布顺序", "turn-1", 2, 2), ("定下先发 staging", "turn-3", 5, 3)]
        assert data["topics"][0]["progress_record"][1]["to_turn_id"] == "turn-5"
        assert data["topics"][0]["progress_record"][1]["to_event_seq"] == 1
        assert data["topics"][0]["progress_record"][1]["written_at"] == 1_700_000_200.0
        assert data["topics"][0]["unrecorded_turn_count"] == 1
        assert data["topics"][0]["unrecorded_turns"] == [
            {"turn_number": 6, "user": "统计一下", "assistant": "共 4 次"}
        ]
        # 响应只投影前端读取的字段：不带 Workspace 归属，也不带只给内部模型读的折叠摘要。
        assert set(data["topics"][0]) == {
            "topic_id",
            "topic_title",
            "topic_summary",
            "last_turn",
            "block_count",
            "total_tokens",
            "model_used",
            "last_update",
            "has_unsettled_interactions",
            "progress_record",
            "unrecorded_turn_count",
            "unrecorded_turns",
        }

    def test_list_topics_empty(self):
        librarian_core = MagicMock()
        librarian_core.get_active_topics_snapshots.return_value = []

        app = _create_test_app(librarian_core)
        client = TestClient(app)

        response = client.get("/api/v1/topics")
        assert response.status_code == 200
        assert response.json()["topics"] == []

    def test_settle_topic(self):
        librarian_core = MagicMock()

        async def manual_settle_result(*, identity_scope, topic_id):
            return TopicSettleResult(
                topic_id=topic_id,
                generation_task_id="task-1",
            )

        app = _create_test_app(librarian_core, settle_and_retire_topic=manual_settle_result)
        client = TestClient(app)

        response = client.post("/api/v1/topics/t1/settle")
        assert response.status_code == 200
        data = response.json()
        assert data["topic_id"] == "t1"
        assert data["generation_task_id"] == "task-1"
        assert data["generation_submitted"] is True

    def test_settle_topic_without_generation_task(self):
        """settle 成功不依赖是否存在 generation task。"""
        librarian_core = MagicMock()

        async def settle_and_retire_topic(*, identity_scope, topic_id):
            return TopicSettleResult(
                topic_id=topic_id,
            )

        app = _create_test_app(librarian_core, settle_and_retire_topic=settle_and_retire_topic)
        client = TestClient(app)

        response = client.post("/api/v1/topics/t1/settle")
        assert response.status_code == 200
        data = response.json()
        assert data["topic_id"] == "t1"
        assert data["generation_task_id"] is None
        assert data["generation_submitted"] is False

    def test_settle_topic_admission_failure_returns_retryable_service_error(self):
        """生成队列拒绝接纳时，HTTP 边界应保留可重试语义。"""
        librarian_core = MagicMock()

        async def reject_settlement(*, identity_scope, topic_id):
            raise TopicSettleAdmissionError("话题内容已保留，可重试")

        app = _create_test_app(
            librarian_core,
            settle_and_retire_topic=reject_settlement,
        )
        client = TestClient(app)

        response = client.post("/api/v1/topics/t1/settle")

        assert response.status_code == 503
        assert response.json() == {
            "error": "patchouli.topic.settle_rejected",
            "detail": "沉淀材料暂未被生成队列接纳，话题内容已保留，可重试",
        }

    def test_settle_topic_missing_returns_not_found(self):
        """不存在的 Topic 应在 HTTP 边界映射为 404。"""
        librarian_core = MagicMock()

        async def reject_missing_topic(*, identity_scope, topic_id):
            raise ResourceNotFoundError(details={"resource": "topic", "topic_id": topic_id})

        app = _create_test_app(
            librarian_core,
            settle_and_retire_topic=reject_missing_topic,
        )
        client = TestClient(app)

        response = client.post("/api/v1/topics/missing/settle")

        assert response.status_code == 404
        assert response.json() == {
            "error": "workspace.resource.not_found",
            "detail": "资源不存在或不可访问",
        }

    def test_settle_internal_key_error_returns_server_error(self):
        """handler 的 KeyError 表示程序缺陷，不能被 HTTP 入口伪装成话题不存在。"""

        async def broken_settlement(*, identity_scope, topic_id):
            raise KeyError("internal state missing")

        app = _create_test_app(MagicMock(), settle_and_retire_topic=broken_settlement)
        client = TestClient(app, raise_server_exceptions=False)

        response = client.post("/api/v1/topics/t1/settle")

        assert response.status_code == 500

    def test_settle_topic_busy_returns_conflict(self):
        """手动沉淀并退役与其他 Topic 写入冲突时应提供可重试的 HTTP 409。"""
        librarian_core = MagicMock()

        async def reject_busy_topic(*, identity_scope, topic_id):
            raise TopicBusyError(f"topic '{topic_id}' 正忙")

        app = _create_test_app(
            librarian_core,
            settle_and_retire_topic=reject_busy_topic,
        )
        client = TestClient(app, raise_server_exceptions=False)

        response = client.post("/api/v1/topics/t1/settle")

        assert response.status_code == 409
        assert response.json() == {
            "error": "patchouli.topic.busy",
            "detail": "话题正在处理，请稍后重试",
        }

    def test_delete_topic(self):
        librarian_core = MagicMock()
        delete_topic = AsyncMock(return_value=TopicDeleteResult(topic_id="t1", removed=True))

        app = _create_test_app(librarian_core, delete_topic=delete_topic)
        client = TestClient(app)

        response = client.delete("/api/v1/topics/t1")
        assert response.status_code == 200
        assert response.json() == {"topic_id": "t1", "removed": True}

    def test_delete_topic_missing(self):
        librarian_core = MagicMock()
        delete_topic = AsyncMock(return_value=TopicDeleteResult(topic_id="missing", removed=False))

        app = _create_test_app(librarian_core, delete_topic=delete_topic)
        client = TestClient(app)

        response = client.delete("/api/v1/topics/missing")
        assert response.status_code == 200
        assert response.json() == {"topic_id": "missing", "removed": False}

    def test_delete_topic_busy_returns_conflict(self):
        """手动删除不得把正在处理中的 Topic 当作普通服务器错误。"""
        librarian_core = MagicMock()

        async def reject_busy_topic(*, identity_scope, topic_id):
            raise TopicBusyError(f"topic '{topic_id}' 正忙")

        app = _create_test_app(librarian_core, delete_topic=reject_busy_topic)
        client = TestClient(app, raise_server_exceptions=False)

        response = client.delete("/api/v1/topics/t1")

        assert response.status_code == 409
        assert response.json() == {
            "error": "patchouli.topic.busy",
            "detail": "话题正在处理，请稍后重试",
        }

    def test_get_topic_detail_projects_numbered_progress_and_unrecorded_turns(self):
        async def get_topic_detail(*, identity_scope, topic_id):
            return _make_detail(progress=True)

        client = TestClient(_create_test_app(MagicMock(), get_topic_detail=get_topic_detail))

        response = client.get("/api/v1/topics/t1")

        assert response.status_code == 200
        data = response.json()
        assert (data["topic_id"], data["topic_title"], data["block_count"]) == ("t1", "发布顺序", 3)
        assert (data["last_update"], data["model_used"]) == (1_700_000_300.0, None)
        assert data["last_turn"] == {"user": "再确认一次", "assistant": "先发 staging，再发生产"}
        assert data["progress_entries"] == [
            {
                "entry_number": 1,
                "text": "先发 staging",
                "written_at": 1_700_000_100.0,
                "first_position": 1,
                "last_position": 2,
                "from_interaction_id": "i1",
                "to_interaction_id": "i2",
                "to_event_seq": 4,
            }
        ]
        assert data["unrecorded_turn_count"] == 1
        assert [turn["turn_number"] for turn in data["unrecorded_turns"]] == [3]
        # 只投影允许交付的字段：不带 Workspace 归属，也不带列表的统计字段。
        assert set(data) == {
            "topic_id",
            "topic_title",
            "topic_summary",
            "block_count",
            "last_update",
            "last_turn",
            "model_used",
            "progress_entries",
            "unrecorded_turn_count",
            "unrecorded_turns",
        }

    def test_get_topic_detail_without_progress_encodes_it_as_null(self):
        async def get_topic_detail(*, identity_scope, topic_id):
            return _make_detail(progress=False)

        client = TestClient(_create_test_app(MagicMock(), get_topic_detail=get_topic_detail))

        data = client.get("/api/v1/topics/t1").json()

        assert (
            data["progress_entries"],
            data["unrecorded_turn_count"],
            data["unrecorded_turns"],
        ) == (
            None,
            None,
            None,
        )

    def test_get_topic_detail_of_a_missing_topic_is_404(self):
        async def get_topic_detail(*, identity_scope, topic_id):
            raise ResourceNotFoundError(details={"resource": "topic", "topic_id": topic_id})

        client = TestClient(_create_test_app(MagicMock(), get_topic_detail=get_topic_detail))

        response = client.get("/api/v1/topics/missing")

        assert response.status_code == 404
        assert response.json()["error"] == "workspace.resource.not_found"
