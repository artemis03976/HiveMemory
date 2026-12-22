from unittest.mock import AsyncMock, Mock, patch

import pytest

from hivememory.components.events.bus import RecordingRuntimeEventSink
from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.config.patchouli import PatchouliConfig
from hivememory.config.shared import SharedConfig
from hivememory.core.errors import StorageOfflineError
from hivememory.infrastructure.model_service import ModelLoadState
from hivememory.memory_library import MemoryLibrary, build_memory_library
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes
from hivememory.patchouli.runtime.bus import PatchouliBus
from hivememory.patchouli.runtime.core import PatchouliRuntime
from tests.helpers.memory_store import open_mid_term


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
        return runtime


@pytest.mark.parametrize(
    ("with_profiles", "missing"), [(False, "AgentProfileStore"), (True, "TopicStore")]
)
def test_runtime_rejects_a_library_without_a_required_store(tmp_path, with_profiles, missing):
    library = (
        build_memory_library(agent_profiles_dir=tmp_path / "agents")
        if with_profiles
        else MemoryLibrary()
    )
    with patch("hivememory.patchouli.runtime.core.build_memory_library", return_value=library):
        with pytest.raises(RuntimeError, match=f"缺少 {missing}"):
            PatchouliRuntime(patchouli_config=PatchouliConfig(), shared_config=SharedConfig())


class TestRuntimeLocalRoutes:
    def test_local_routes_exclude_public_workflow_mirrors(self):
        routes = set(PatchouliLocalRoutes.ALL)
        assert not any(route.startswith("patchouli.public.") for route in routes)

    @pytest.mark.asyncio
    async def test_mount_local_routes_registers_the_assembled_capabilities(self):
        """只挂载装配了的能力：话题、短期记忆、Agent Profile 与存储可用性；短期记忆停用时
        短期路由同样挂载，中期记忆与记忆生成没有挂载。"""
        runtime = _create_runtime()
        service = Mock()

        runtime.mount_local_routes(service)

        assert await runtime.local_bus.request(PatchouliLocalRoutes.RUNTIME_STORAGE_HEALTH) is False
        assert set(runtime.list_local_routes()) == {
            PatchouliLocalRoutes.RUNTIME_STORAGE_HEALTH,
            PatchouliLocalRoutes.GET_AGENT_PROFILE,
            PatchouliLocalRoutes.TOPIC_RECEIVE_INTERACTION,
            PatchouliLocalRoutes.TOPIC_PREPARE,
            PatchouliLocalRoutes.TOPIC_OF_INTERACTION,
            PatchouliLocalRoutes.TOPIC_LIST_WORKSPACES,
            PatchouliLocalRoutes.TOPIC_LIST_OVERVIEWS,
            PatchouliLocalRoutes.TOPIC_READ_INTERACTIONS,
            PatchouliLocalRoutes.SHORT_TERM_READ_ENTRIES,
            PatchouliLocalRoutes.SHORT_TERM_GET_SCHEDULED_UNTIL,
            PatchouliLocalRoutes.SHORT_TERM_SUBMIT_PROGRESS_TASKS,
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
    async def test_mid_term_health_reports_record_and_index_failures(self, tmp_path, caplog):
        async with open_mid_term(tmp_path) as stack:
            assert await PatchouliRuntime.check_storage_health(stack.store) is True

            stack.index.fail_with = StorageOfflineError(details={"operation": "test"})
            assert await PatchouliRuntime.check_storage_health(stack.store) is False
            assert "vector_index" in caplog.text
            stack.index.fail_with = None

        caplog.clear()
        assert await PatchouliRuntime.check_storage_health(stack.store) is False
        assert "record_store" in caplog.text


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
