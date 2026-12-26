"""Actor 记忆操作的授权与读取，权限只由 Workspace 确定。"""

from __future__ import annotations

from hivememory.core.access import WorkingActor, WorkspaceOperation
from hivememory.core.models import IdentityScope, MemoryAtom, ReferenceResolution
from hivememory.core.protocol.models import RetrievalRequest
from hivememory.workspace.authorization import WorkspaceOperationAuthorizer
from hivememory.workspace.contracts.operations import (
    ResolveReferencesRequest,
    ResolveRunTargetRequest,
    RetrieveRequest,
)
from hivememory.workspace.resolution.memory import MemoryReader


class ActorMemoryService:
    """以工作 actor 逐次授权，读取范围由本次授权产生。"""

    def __init__(
        self, *, operation_authorizer: WorkspaceOperationAuthorizer, memory_reader: MemoryReader
    ) -> None:
        self._authorizer = operation_authorizer
        self._reader = memory_reader

    async def resolve_references(
        self,
        request: ResolveReferencesRequest,
        *,
        actor: WorkingActor,
    ) -> list[ReferenceResolution]:
        """读取引用（``memory.read``）。

        逐项结果保留顺序与重复项。引用的记录还没有提供方，这里不记录。读取不确定话题。
        """
        scope = self._authorize(actor, WorkspaceOperation.MEMORY_READ)
        return await self._reader.resolve_references(list(request.aliases), scope=scope)

    async def resolve_run_target(
        self,
        request: ResolveRunTargetRequest,
        *,
        actor: WorkingActor,
    ) -> ReferenceResolution:
        """解析 RUN 的单个执行目标（``memory.run``），不记录引用。

        RUN 与 READ 独立授权；资源可见性沿用同一读取视图，返回中立解析结果，
        供 Actor 的工具运行时给出 pending、重定向与已结束句柄的提示。没有记忆可以
        运行：解析到的记忆都会被拒绝，不构成一次使用，因此不记录引用。
        """
        scope = self._authorize(actor, WorkspaceOperation.MEMORY_RUN)
        (resolution,) = await self._reader.resolve_references([request.alias], scope=scope)
        return resolution

    async def retrieve(
        self,
        request: RetrieveRequest,
        *,
        actor: WorkingActor,
    ) -> list[MemoryAtom]:
        """语义检索（``memory.search``）：保持领域排序，结果协作预热缓存。

        调用方只提交检索参数：检索请求由本层用授权返回的可信 scope 构造，
        ``IdentityScope`` 不进入调用方输入，
        不能据请求体重新选择 Workspace。
        """
        scope = self._authorize(actor, WorkspaceOperation.MEMORY_SEARCH)
        retrieval = RetrievalRequest(
            semantic_query=request.semantic_query,
            keywords=list(request.keywords),
            identity_scope=scope,
            filters=request.filters,
        )
        return await self._reader.search(retrieval, scope=scope)

    def _authorize(self, actor: WorkingActor, operation: WorkspaceOperation) -> IdentityScope:
        """在 backing 调用前对驻留 Workspace 执行操作授权，返回组装的可信 scope。"""
        return self._authorizer.authorize_agent(actor, operation, actor.workspace)
