"""
中期记忆的存储 Port：记录系统、派生向量索引与变更通知

记录系统保存记忆原子的唯一真相，向量索引只存预过滤投影与签名、可以随时从记录系统重建；
两者由 MidTermMemoryStore 协调。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Literal, Protocol
from uuid import UUID

from hivememory.core.models import (
    ActorIdentity,
    MemoryAtom,
    WorkspaceIdentity,
    WorkspaceMemoryKey,
)
from hivememory.core.models.memory_change import MemoryChangeEvent
from hivememory.memory_library.models import StorageHealthComponent

if TYPE_CHECKING:
    from hivememory.core.models.query import QueryFilters

#: 中期记忆的状态：``active`` 在热检索中，``dormant`` 已退出热检索、只按 ID 精确可查。
MemoryState = Literal["active", "dormant"]

#: 存量迁移与索引对账共用的记录系统元数据键。
VECTOR_INDEX_MODEL_KEY = "vector_index_model"


@dataclass(frozen=True)
class IndexSignature:
    """一条记忆在向量索引中的签名。

    ``vector_input_hash`` 是两份向量编译文本（dense 与 sparse）的哈希，代表点上现有向量
    对应的内容；``projection_hash`` 是预过滤投影字段的哈希。两者都相同时点无需改动。
    """

    vector_input_hash: str
    projection_hash: str


class MemoryChangePublisherPort(Protocol):
    """中期库注入的内联失效通知端口；Store 不持有总线。"""

    async def publish_change(self, payload: MemoryChangeEvent) -> None:
        """等待本次失效通知的订阅者执行完毕。"""
        ...


class MemoryRecordStoragePort(ABC):
    """
    中期记忆记录系统 Port — 记忆原子的唯一真相与活跃/休眠状态。

    读取只返回 ``active`` 的记忆，除非方法名另有说明；按 ``WorkspaceMemoryKey`` 的读写是内部
    可信路径，只按归属定位，不做 actor 读取策略判断（由调用方以 ``memory_is_readable`` 复核）。
    同一 Workspace 内活跃记忆的 alias 唯一由存储约束保证，冲突以 ``MemoryAliasConflictError``
    报告。

    实现：
        SQLiteMemoryRecordStore
    """

    @abstractmethod
    async def initialize(self) -> None:
        """打开存储并建立表结构；其余方法在它之后调用。"""

    @abstractmethod
    async def close(self) -> None: ...

    @abstractmethod
    async def get_meta(self, key: str) -> str | None: ...

    @abstractmethod
    async def set_meta(self, key: str, value: str) -> None: ...

    @abstractmethod
    async def get_active(self, key: WorkspaceMemoryKey) -> MemoryAtom | None: ...

    @abstractmethod
    async def get_active_many(
        self, belong_to: WorkspaceIdentity, memory_ids: Sequence[UUID]
    ) -> dict[UUID, MemoryAtom]:
        """批量读取活跃记忆，不存在或已休眠的 ID 不出现在结果中。"""

    @abstractmethod
    async def get_active_by_alias(
        self, belong_to: WorkspaceIdentity, alias: str
    ) -> MemoryAtom | None: ...

    @abstractmethod
    async def list_alias_holders(
        self, belong_to: WorkspaceIdentity, alias: str, *, limit: int
    ) -> list[UUID]: ...

    @abstractmethod
    async def is_dormant(self, key: WorkspaceMemoryKey) -> bool: ...

    @abstractmethod
    async def page_active(
        self,
        belong_to: WorkspaceIdentity,
        *,
        filters: QueryFilters,
        reader: ActorIdentity | None,
        limit: int,
        cursor: str | None,
    ) -> tuple[list[MemoryAtom], str | None]:
        """按 memory_id 顺序读取一页，返回本页与下一页第一条的 memory_id（取完时为 None）。

        ``reader`` 为 None 时不按 actor 读取策略预过滤（管理读取）。
        """

    @abstractmethod
    async def count_active(
        self,
        belong_to: WorkspaceIdentity,
        *,
        filters: QueryFilters,
        reader: ActorIdentity | None,
    ) -> int: ...

    @abstractmethod
    async def list_active(self, limit: int | None = None) -> list[MemoryAtom]:
        """进程级遍历全部活跃记忆（不限 Workspace），供维护与对账。"""

    @abstractmethod
    async def has_active(self) -> bool: ...

    @abstractmethod
    async def upsert(self, memory: MemoryAtom) -> None:
        """提交完整记忆；新记忆为 active，已有的记忆保持原状态。"""

    @abstractmethod
    async def patch(
        self, key: WorkspaceMemoryKey, apply: Callable[[MemoryAtom], MemoryAtom]
    ) -> MemoryAtom | None:
        """在一个事务内读取活跃记忆、套用 ``apply`` 并写回；不存在时返回 None。"""

    @abstractmethod
    async def delete_active(self, key: WorkspaceMemoryKey) -> bool:
        """显式删除活跃记忆，并在同一事务写下删除记录；未命中返回 False。"""

    @abstractmethod
    async def archive(self, key: WorkspaceMemoryKey) -> MemoryAtom:
        """活跃记忆转为休眠并记下归档事件；不存在或已休眠时抛 ``ValueError``。"""

    @abstractmethod
    async def revive(self, key: WorkspaceMemoryKey) -> MemoryAtom:
        """休眠记忆转回活跃并记下复活事件；不存在或未休眠时抛 ``ValueError``。"""

    @abstractmethod
    async def commit_merge(self, retained: MemoryAtom, absorbed_key: WorkspaceMemoryKey) -> None:
        """在一个事务内删除被吸收的记忆并写回保留的记忆。"""

    @abstractmethod
    async def import_legacy(
        self,
        records: Sequence[tuple[MemoryAtom, MemoryState, datetime | None]],
        meta: Mapping[str, str],
    ) -> None:
        """在一个事务内导入存量记忆（状态与归档时间）并写入库级元数据。"""

    @abstractmethod
    async def check_health(self) -> StorageHealthComponent: ...


class VectorIndexPort(ABC):
    """
    派生向量检索索引 Port — 只存向量与预过滤投影，内容与可见性的最终判断在记录系统。

    每个点带两个签名哈希：向量输入哈希代表点上现有向量对应的内容，投影哈希代表预过滤字段；
    调用方据此判断一条记忆的点是否需要重算向量或只改投影。

    实现：
        QdrantVectorIndex
    """

    @property
    @abstractmethod
    def model_id(self) -> str:
        """写入向量所用嵌入模型的标识。"""

    @abstractmethod
    def signature(self, memory: MemoryAtom) -> IndexSignature:
        """一条记忆在索引中应有的签名。"""

    @abstractmethod
    async def stored_signature(self, key: WorkspaceMemoryKey) -> IndexSignature | None:
        """点上现有的签名；点不存在时返回 None。"""

    @abstractmethod
    async def stored_signatures(self) -> dict[WorkspaceMemoryKey, IndexSignature]:
        """全部点的签名，供对账批量比较。"""

    @abstractmethod
    async def write_with_vectors(self, memory: MemoryAtom, signature: IndexSignature) -> None:
        """计算向量并整点写入投影与签名。"""

    @abstractmethod
    async def write_projection(self, memory: MemoryAtom, signature: IndexSignature) -> None:
        """保留向量，整份替换投影与签名。"""

    @abstractmethod
    async def delete(self, key: WorkspaceMemoryKey) -> None: ...

    @abstractmethod
    async def search_keys(
        self,
        belong_to: WorkspaceIdentity,
        query: str,
        top_k: int,
        filters: QueryFilters,
        mode: str,
        score_threshold: float,
        *,
        from_actor: ActorIdentity,
        enforce_actor_visibility: bool,
    ) -> list[tuple[UUID, float]]:
        """按归属、读取策略与业务过滤预过滤后检索，返回 memory_id 与分数，按分数降序。"""

    @abstractmethod
    async def recreate(self) -> None:
        """删除并按当前嵌入模型的维度重建空索引。"""

    @abstractmethod
    async def count(self) -> int: ...

    @abstractmethod
    async def check_health(self) -> StorageHealthComponent: ...


__all__ = [
    "VECTOR_INDEX_MODEL_KEY",
    "IndexSignature",
    "MemoryChangePublisherPort",
    "MemoryRecordStoragePort",
    "MemoryState",
    "VectorIndexPort",
]
