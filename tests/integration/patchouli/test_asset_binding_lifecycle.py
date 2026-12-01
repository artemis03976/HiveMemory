"""TopicAssetBinding 与 WorkspaceAssetStore remove/acquire 竞态集成测试。

使用真实 ``InMemoryWorkspaceAssetStore``、``ShortTermMemoryStore`` 与
``PerceptionFamiliar`` 验证跨 Store 竞态的结果：
- remove-before-acquire：本轮无使用事实，不建立 binding；
- acquire-before-remove：已有 lease 可完成，成功 Interaction 后留下 binding；
- remove 后历史 binding 保留，但新 acquire 稳定失败。
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from hivememory.config.patchouli import PerceptionEngineConfig
from hivememory.core.errors import AssetRemovedError
from hivememory.core.models import (
    AssetRepresentationKind,
    WorkspaceAssetMetadata,
)
from hivememory.core.protocol.models import InteractionPayload
from hivememory.engines.perception.memory_perception_engine import MemoryPerceptionEngine
from hivememory.memory_library.adapters.short_term import JsonlShortTermStorage
from hivememory.memory_library.stores import ShortTermMemoryStore
from hivememory.patchouli.services.perception import PerceptionFamiliar
from hivememory.patchouli.services.topic_working_set import TopicWorkingSet
from hivememory.workspace.assets.store import InMemoryWorkspaceAssetStore
from tests.helpers.sessions import make_interaction_payload
from tests.helpers.workspace import make_identity_scope, make_workspace_identity


def _make_ready_asset(asset_store: InMemoryWorkspaceAssetStore, workspace):
    """构造一个 READY 的 RAW 资产并返回 (asset, ref)。"""
    handle = asset_store.create_asset(
        workspace,
        WorkspaceAssetMetadata(
            kind="image",
            display_name="diagram",
            media_type="image/png",
            size_bytes=4,
            required_representation_kind=AssetRepresentationKind.RAW,
        ),
        client_operation_id="op-1",
    )
    asset = asset_store.register_raw_representation(
        workspace,
        handle.asset_ref,
        content_object=b"data",
        content_hash="hash",
        producer="test",
        producer_version="1",
    )
    return asset, handle.asset_ref


def _make_familiar_with_store(tmp_path):
    """组装真实 Familiar + Store（binding 写入走 receive_interaction 真实链路）。"""
    store = ShortTermMemoryStore(JsonlShortTermStorage(tmp_path / "topics"))
    familiar = PerceptionFamiliar(
        engine=MemoryPerceptionEngine(config=PerceptionEngineConfig(fold_token_threshold=999999)),
        fold_summary_writer=Mock(),
        progress_writer=None,
        naming_writer=None,
        store=store,
        working_set=TopicWorkingSet(),
        bus=Mock(request=AsyncMock(return_value=None)),
        config=SimpleNamespace(settle_after_seconds=900),
    )
    return familiar, store


def _payload() -> InteractionPayload:
    return make_interaction_payload("q", "a")


def test_remove_before_acquire_establishes_no_binding(tmp_path):
    asset_store = InMemoryWorkspaceAssetStore()
    _, store = _make_familiar_with_store(tmp_path)
    workspace = make_workspace_identity(owner_user_id="u1")
    asset, ref = _make_ready_asset(asset_store, workspace)

    topic = store.create(workspace)
    asset_store.remove_asset(workspace, ref)

    # remove 后 acquire 失败 -> 本轮没有使用事实，也就无从建立 binding。
    with pytest.raises(AssetRemovedError):
        asset_store.acquire_ready_representation(workspace, ref)

    assert asset.asset_id
    assert store.get(workspace, topic.topic_id).bindings == ()


@pytest.mark.asyncio
async def test_acquire_before_remove_leaves_binding_and_blocks_future_acquire(tmp_path):
    asset_store = InMemoryWorkspaceAssetStore()
    familiar, store = _make_familiar_with_store(tmp_path)
    workspace = make_workspace_identity(owner_user_id="u1")
    asset, ref = _make_ready_asset(asset_store, workspace)

    topic = store.create(workspace)

    # acquire 先于 remove：已有 lease 可完成本轮使用。
    lease = asset_store.acquire_ready_representation(workspace, ref)
    assert lease.representation.asset_id == asset.asset_id

    # remove 发生在 acquire 之后；既有 lease 仍有效，但后续 acquire 被拒绝。
    asset_store.remove_asset(workspace, ref)

    # 成功 Interaction 在 remove 后提交 binding：记录 remove 前已发生的真实使用。
    await familiar.receive_interaction(
        _payload(),
        belong_to=workspace,
        from_actor=make_identity_scope(user_id="u1").actor_identity,
        target_topic_id=topic.topic_id,
        interaction_id="i1",
        asset_refs=(ref,),
    )

    bindings = store.get(workspace, topic.topic_id).bindings
    assert len(bindings) == 1
    assert bindings[0].asset_id == asset.asset_id

    # 历史 binding 不恢复当前可用性；新 acquire 仍稳定失败。
    with pytest.raises(AssetRemovedError):
        asset_store.acquire_ready_representation(workspace, ref)


@pytest.mark.asyncio
async def test_commit_before_remove_preserves_binding(tmp_path):
    asset_store = InMemoryWorkspaceAssetStore()
    familiar, store = _make_familiar_with_store(tmp_path)
    workspace = make_workspace_identity(owner_user_id="u1")
    asset, ref = _make_ready_asset(asset_store, workspace)

    topic = store.create(workspace)

    lease = asset_store.acquire_ready_representation(workspace, ref)
    await familiar.receive_interaction(
        _payload(),
        belong_to=workspace,
        from_actor=make_identity_scope(user_id="u1").actor_identity,
        target_topic_id=topic.topic_id,
        interaction_id="i1",
        asset_refs=(ref,),
    )

    asset_store.remove_asset(workspace, ref)

    # remove 只终止后续可用性，不改写历史使用事实。
    bindings = store.get(workspace, topic.topic_id).bindings
    assert len(bindings) == 1
    assert lease.asset_ref.token == ref.token
