from unittest.mock import AsyncMock, Mock, patch

import pytest

from hivememory.components.events.bus import RecordingRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.config.patchouli import PatchouliConfig
from hivememory.config.shared import SharedConfig
from hivememory.infrastructure.model_service import ModelLoadState
from hivememory.memory_library.models import StorageHealthComponent, StorageHealthReport
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.runtime.bus import PatchouliBus
from hivememory.patchouli.runtime.core import PatchouliRuntime


def _create_runtime():
    with (
        patch.object(PatchouliRuntime, "_init_infrastructure"),
        patch.object(
            PatchouliRuntime,
            "_build_engines",
            return_value={
                "generation": Mock(),
                "lifecycle": Mock(),
                "retrieval": Mock(),
                "artifact": Mock(),
            },
        ),
        patch.object(PatchouliRuntime, "_register_services"),
    ):
        patchouli_config = Mock()
        patchouli_config.perception.topic_dir = "topics"
        patchouli_config.perception.max_resident_topics = 5
        patchouli_config.agent_profiles.root_dir = "agents"
        patchouli_config.short_term.enabled = False
        runtime_events = RecordingRuntimeEventSink()
        runtime = PatchouliRuntime(
            patchouli_config=patchouli_config,
            shared_config=Mock(),
            runtime_events=RuntimeEventPublisher(runtime_events),
        )
        runtime._test_runtime_events = runtime_events
        runtime._services = {
            "retrieval": Mock(),
            "generation": Mock(),
            "lifecycle": Mock(),
        }
        runtime.storage = Mock()
        runtime.memory_library = Mock()
        runtime.memory_library.mid_term.upsert = Mock()
        runtime.memory_library.mid_term.delete = Mock()
        return runtime


class TestRuntimeLocalRoutes:
    def test_local_routes_exclude_public_workflow_mirrors(self):
        routes = set(PatchouliLocalRoutes.ALL)
        assert not any(route.startswith("patchouli.public.") for route in routes)

    def test_mount_local_routes_registers_the_assembled_capabilities(self):
        """只挂载装配了的能力：话题、感知入口、短期记忆、Agent Profile 与存储可用性；短期记忆停用时
        它的路由同样挂载，中期记忆与记忆生成没有挂载。"""
        runtime = _create_runtime()
        service = Mock()

        runtime.mount_local_routes(service)

        assert set(runtime.list_local_routes()) == {
            PatchouliLocalRoutes.RUNTIME_STORAGE_HEALTH,
            PatchouliLocalRoutes.GET_AGENT_PROFILE,
            PatchouliLocalRoutes.TOPIC_RECEIVE_INTERACTION,
            PatchouliLocalRoutes.TOPIC_PREPARE,
            PatchouliLocalRoutes.TOPIC_OF_INTERACTION,
            PatchouliLocalRoutes.TOPIC_LIST_WORKSPACES,
            PatchouliLocalRoutes.TOPIC_LIST_OVERVIEWS,
            PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS,
            PatchouliLocalRoutes.PERCEPTION_SCHEDULE_PROGRESS,
            PatchouliLocalRoutes.SHORT_TERM_GET_SCHEDULED_UNTIL,
            PatchouliLocalRoutes.SHORT_TERM_ENQUEUE_PROGRESS,
            PatchouliLocalRoutes.SHORT_TERM_RETRY_FAILED_PROGRESS,
        }

    def test_unmount_local_routes_removes_declared_routes(self):
        runtime = _create_runtime()
        runtime.mount_local_routes(Mock())

        runtime.unmount_local_routes()

        assert set(runtime.list_local_routes()).isdisjoint(set(PatchouliLocalRoutes.ALL))

    @pytest.mark.asyncio
    async def test_missing_local_route_raises_explicit_key_error(self):
        bus = PatchouliBus()

        with pytest.raises(KeyError, match="missing.route"):
            await bus.request("missing.route")


class TestRuntimeStorageHealth:
    @pytest.mark.asyncio
    async def test_check_storage_health_uses_memory_library_report(self):
        runtime = _create_runtime()
        runtime.memory_library.check_storage_health = AsyncMock(
            return_value=StorageHealthReport(
                components=(
                    StorageHealthComponent("record_store", True),
                    StorageHealthComponent("vector_index", True),
                )
            )
        )

        assert await runtime.check_storage_health() is True
        runtime.memory_library.check_storage_health.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_check_storage_health_returns_false_on_required_failure(self):
        runtime = _create_runtime()
        runtime.memory_library.check_storage_health = AsyncMock(
            return_value=StorageHealthReport(
                components=(
                    StorageHealthComponent(
                        "vector_index",
                        False,
                        detail="qdrant down",
                    ),
                )
            )
        )

        assert await runtime.check_storage_health() is False
        runtime.memory_library.check_storage_health.assert_awaited_once()


class TestRuntimeRerankerAssembly:
    """重排序服务按 retrieval.reranker 装配，与召回策略无关。"""

    @staticmethod
    def _build_runtime(retrieval: dict) -> tuple[PatchouliRuntime, Mock]:
        reranker_factory = Mock()
        with (
            patch("hivememory.infrastructure.storage.QdrantMemoryStore"),
            patch(
                "hivememory.infrastructure.rerank.get_fast_embed_reranker_service",
                reranker_factory,
            ),
            patch.object(PatchouliRuntime, "_build_memory_library"),
            patch.object(PatchouliRuntime, "_build_engines", return_value={}),
            patch.object(PatchouliRuntime, "_register_services"),
        ):
            runtime = PatchouliRuntime(
                patchouli_config=PatchouliConfig.model_validate({"retrieval": retrieval}),
                shared_config=SharedConfig(),
            )
            # 构造时不装配中期记忆；这里直接调用保留的基础设施初始化。
            runtime._init_infrastructure()
        return runtime, reranker_factory

    def test_enabled_reranker_is_built_for_any_retriever_type(self):
        """装配只读取 retrieval.reranker，召回类型不参与判断，取 dense 代表。"""
        _, reranker_factory = self._build_runtime(
            {
                "retriever": {"type": "dense"},
                "reranker": {"enabled": True, "model_name": "test/reranker"},
            }
        )

        reranker_factory.assert_called_once()
        assert reranker_factory.call_args.kwargs["config"].model_name == "test/reranker"

    def test_disabled_reranker_is_not_built(self):
        runtime, reranker_factory = self._build_runtime(
            {"retriever": {"type": "dense"}, "reranker": {"enabled": False}}
        )

        assert runtime.reranker_service is None
        reranker_factory.assert_not_called()


class TestRuntimeModelReadiness:
    """模型就绪要求每个启用的模型都就绪；关闭的重排模型不参与判断。"""

    @staticmethod
    def _model_service(*, ready: bool) -> Mock:
        service = Mock()
        service.is_ready.return_value = ready
        return service

    @pytest.mark.parametrize(
        ("embedding_ready", "reranker_ready"),
        [(False, True), (True, False)],
        ids=["embedding-not-ready", "reranker-not-ready"],
    )
    def test_any_enabled_model_not_ready_makes_models_not_ready(
        self, embedding_ready, reranker_ready
    ):
        runtime = _create_runtime()
        runtime.storage.embedding_service = self._model_service(ready=embedding_ready)
        runtime.reranker_service = self._model_service(ready=reranker_ready)

        assert runtime.is_models_ready() is False

    def test_failed_models_lists_only_models_whose_last_load_failed(self):
        runtime = _create_runtime()
        runtime.storage.embedding_service = Mock(model_name="embed", state=ModelLoadState.FAILED)
        runtime.reranker_service = Mock(model_name="rerank", state=ModelLoadState.LOADING)

        assert runtime.failed_models() == ["embed"]

    def test_disabled_reranker_does_not_block_readiness(self):
        runtime = _create_runtime()
        runtime.storage.embedding_service = self._model_service(ready=True)
        runtime.reranker_service = None

        assert runtime.is_models_ready() is True

    @pytest.mark.asyncio
    async def test_unload_idle_models_reports_only_models_unloaded_this_cycle(self):
        """只返回本次卸载的模型名；都没有卸载时为空，调度器据此不发事件。"""
        runtime = _create_runtime()
        runtime.storage.embedding_service = Mock(model_name="embedding-model")
        runtime.storage.embedding_service.unload_if_idle = AsyncMock(return_value=True)
        runtime.reranker_service = Mock(model_name="reranker-model")
        runtime.reranker_service.unload_if_idle = AsyncMock(return_value=False)

        assert await runtime.unload_idle_models() == ["embedding-model"]

    @pytest.mark.asyncio
    async def test_warmup_failure_of_one_model_does_not_skip_the_others(self):
        """预热失败只记录日志，其余模型照常加载。"""
        runtime = _create_runtime()
        runtime.storage.embedding_service = Mock()
        runtime.storage.embedding_service.load = AsyncMock(side_effect=OSError("model missing"))
        runtime.reranker_service = Mock()
        runtime.reranker_service.load = AsyncMock()

        await runtime.warmup_models()

        runtime.reranker_service.load.assert_awaited_once()
