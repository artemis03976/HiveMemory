"""真实 root 服务、授权者与总线协作，逐方法验收 root 边界与 system 交付。"""

from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID

import pytest

from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.config.attachments import AttachmentParserConfig
from hivememory.core.access import WorkspaceOperation
from hivememory.core.errors import OperationDeniedError
from hivememory.core.models import (
    ActorIdentity,
    AgentProfile,
    IdentityScope,
    StoredAgentProfile,
    WorkspaceAssetState,
)
from hivememory.gateway.contracts import GatewayPublicRoutes
from hivememory.patchouli.contracts import PatchouliRoutes
from hivememory.workspace.assets.store import InMemoryWorkspaceAssetStore
from hivememory.workspace.capability.root import (
    RootAgentProfileService,
)
from tests.helpers.attachment_parsing import ChunkedSource, make_upload_service
from tests.helpers.workspace import (
    make_access_composition,
    make_actor_access_record,
    make_workspace_identity,
)

_MEMORY_ID = UUID("da42f85f-63c6-44c1-b7c8-5b7084133508")


@dataclass(frozen=True)
class _Case:
    """一个管理方法对应的公共路由与合法输入，不携带授权结果。

    ``route`` 是方法最终交付的路由；没有可交付路由的方法为 ``None``。
    """

    service: str
    method: str
    route: str | None
    arguments: tuple = ()
    keywords: tuple[tuple[str, object], ...] = ()


_ROUTED_CASES = [
    _Case(
        "profiles",
        "create_agent_profile",
        PatchouliRoutes.AGENT_PROFILE_CREATE,
        ("worker", {"title": "Worker"}),
    ),
    _Case(
        "profiles",
        "update_agent_profile",
        PatchouliRoutes.AGENT_PROFILE_UPDATE,
        ("worker", {"title": "Worker"}),
    ),
    _Case("profiles", "delete_agent_profile", PatchouliRoutes.AGENT_PROFILE_DELETE, ("worker",)),
    _Case("profiles", "list_agent_profiles", PatchouliRoutes.AGENT_PROFILE_LIST),
]
# 这些管理方法需要的能力还没有提供方，没有可交付的路由。
_UNSCOPED_ROUTES = frozenset(
    {
        PatchouliRoutes.AGENT_PROFILE_CREATE,
        PatchouliRoutes.AGENT_PROFILE_UPDATE,
        PatchouliRoutes.AGENT_PROFILE_DELETE,
        PatchouliRoutes.AGENT_PROFILE_LIST,
    }
)
# 上传不经 Patchouli 路由，副作用落在进程内资产 Store。
_UPLOAD_CASE = _Case(
    "assets",
    "upload_asset",
    None,
    keywords=(
        ("file_name", "sample.txt"),
        ("declared_media_type", "text/plain"),
        ("client_operation_id", "upload-1"),
    ),
)
_CASES = [*_ROUTED_CASES, _UPLOAD_CASE]


class _OwnerBoundary:
    """资源 owner 与 Gateway 的外部替身；记录收到的请求并提供管理服务所需的领域结果。"""

    def __init__(self, bus: GlobalSystemBus) -> None:
        self.accepted: list[tuple[str, IdentityScope | None]] = []
        routes = {GatewayPublicRoutes.PROCESS}
        routes.update(case.route for case in _ROUTED_CASES)
        for route in routes:
            bus.register(route, self._handler(route))

    def _handler(self, route):
        async def handle(*args, **kwargs):
            scope = kwargs.get("identity_scope")
            self.accepted.append((route, scope))
            if route in {
                PatchouliRoutes.AGENT_PROFILE_CREATE,
                PatchouliRoutes.AGENT_PROFILE_UPDATE,
            }:
                return StoredAgentProfile(
                    profile=AgentProfile(agent_id="worker", title="Worker"),
                    saved_at=datetime(2026, 10, 10, tzinfo=UTC),
                )
            if route == PatchouliRoutes.AGENT_PROFILE_LIST:
                return []
            return True

        return handle


def _services(composition):
    """root 服务不装配 actor 读取视图，外部 owner 只在公共总线边界替换。"""
    bus = GlobalSystemBus()
    owner = _OwnerBoundary(bus)
    store = InMemoryWorkspaceAssetStore()
    services = {
        "profiles": RootAgentProfileService(bus, operation_authorizer=composition.authorizer),
        "assets": make_upload_service(
            store=store, parser_config=AttachmentParserConfig(), access_composition=composition
        ),
    }
    return services, owner, store


class _UploadSource(ChunkedSource):
    """记录读取副作用的字节源，验证 root 拒绝不会消费上传内容。"""

    def __init__(self) -> None:
        super().__init__(b"root upload")
        self.read_count = 0

    async def read(self, size: int = -1) -> bytes:
        self.read_count += 1
        return await super().read(size)


async def _invoke(case, services, composition, actor, upload_source=None):
    """以请求输入调用真实管理入口，上传字节源由每次场景独立创建。"""
    kwargs = dict(case.keywords)
    if case.service == "assets":
        kwargs["source"] = upload_source or _UploadSource()
    return await getattr(services[case.service], case.method)(
        *case.arguments, **kwargs, target_workspace=composition.default_workspace, actor=actor
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("case", _CASES, ids=lambda case: case.method)
async def test_each_root_method_rejects_non_system_before_owner_or_asset_effects(case):
    """全部 actor 操作许可也不能授予任何管理方法，拒绝先于 owner 与资产注册。"""
    composition = make_access_composition(
        [
            make_actor_access_record(
                owner_user_id="u1", allowed_operations=frozenset(WorkspaceOperation)
            )
        ]
    )
    services, owner, store = _services(composition)
    actor = await composition.authenticate()
    upload_source = _UploadSource()

    with pytest.raises(OperationDeniedError) as excinfo:
        await _invoke(case, services, composition, actor, upload_source=upload_source)

    assert excinfo.value.details["reason"] == "root_required"
    assert owner.accepted == []
    assert upload_source.read_count == 0
    assert store.list_workspace_assets(make_workspace_identity(owner_user_id="u1")) == []


async def _system_root_services():
    """只登记 system 的空白名单准入，root 能力不依赖任何 actor 操作。"""
    composition = make_access_composition(
        [
            make_actor_access_record(
                owner_user_id="u1", agent_id="system", allowed_operations=frozenset()
            )
        ]
    )
    services, owner, store = _services(composition)
    actor = await composition.authenticate(agent_id="system")
    return composition, services, owner, store, actor


@pytest.mark.asyncio
@pytest.mark.parametrize("case", _ROUTED_CASES, ids=lambda case: case.method)
async def test_each_routed_root_method_reaches_owner_as_system_without_actor_operations(case):
    """system 只经准入与目标校验即可调用管理路由，owner 收到 system 发起的可信 scope。"""
    composition, services, owner, _store, actor = await _system_root_services()

    await _invoke(case, services, composition, actor)

    system_scope = IdentityScope(
        actor_identity=ActorIdentity(user_id="u1", agent_id="system"),
        workspace_identity=composition.default_workspace,
    )
    assert owner.accepted == [
        (case.route, None if case.route in _UNSCOPED_ROUTES else system_scope)
    ]


@pytest.mark.asyncio
async def test_root_upload_registers_asset_as_system_without_actor_operations():
    """上传经 root 授权后注册并解析资产，不经过 Patchouli 路由。"""
    composition, services, owner, store, actor = await _system_root_services()

    receipt = await _invoke(_UPLOAD_CASE, services, composition, actor)

    assert receipt.handle.asset.state == WorkspaceAssetState.READY
    assert receipt.handle.asset.representations[1].content_object["text"] == "root upload"
    assert len(store.list_workspace_assets(make_workspace_identity(owner_user_id="u1"))) == 1
    assert owner.accepted == []
