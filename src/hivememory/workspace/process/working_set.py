"""任务进程持有的附件租借与本轮实际使用的引用。"""

from __future__ import annotations

from dataclasses import dataclass, field

from hivememory.core.models.workspace_asset import (
    RepresentationLease,
    WorkspaceAssetRef,
)


@dataclass
class ProcessWorkingSet:
    """CPU 分配时登记租借，关闭时一次取出并释放。封口只记录实际使用的附件。"""

    attachment_leases: list[RepresentationLease] = field(default_factory=list)
    used_attachments: tuple[WorkspaceAssetRef, ...] = ()

    def register_lease(self, lease: RepresentationLease) -> None:
        """登记一项已取得的附件租借，随进程关闭统一释放。"""
        self.attachment_leases.append(lease)

    def remove_lease(self, lease: RepresentationLease) -> None:
        """把单个租借移出工作集（由取得方立即释放时使用）；未登记时忽略。"""
        if lease in self.attachment_leases:
            self.attachment_leases.remove(lease)

    def take_leases(self) -> list[RepresentationLease]:
        """取出全部待释放的租借；重复调用返回空列表。"""
        leases, self.attachment_leases = self.attachment_leases, []
        return leases


__all__ = [
    "ProcessWorkingSet",
]
