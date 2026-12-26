"""Import Bus 的暂停与可恢复错误分类。"""

from __future__ import annotations

from typing import Literal

from hivememory.core.errors import (
    DomainError,
    ResourceUnavailableError,
    StorageOfflineError,
    StorageReadError,
)
from hivememory.core.protocol.gateway import GatewayTimeoutError

ImportUnavailableReason = Literal["gateway_unavailable", "shutting_down"]


class ImportBusUnavailableError(DomainError):
    """导入暂时无法完成，连接器保留游标并以同一轮次稍后重发。"""

    code = "import_bus.unavailable"

    def __init__(self, *, reason: ImportUnavailableReason) -> None:
        super().__init__(details={"reason": reason})


def is_recoverable_gateway_error(error: BaseException) -> bool:
    """只把超时与明确的只读依赖故障视为可重试；未知异常、授权拒绝与取消传播。"""
    return isinstance(
        error,
        (
            TimeoutError,
            GatewayTimeoutError,
            StorageOfflineError,
            StorageReadError,
            ResourceUnavailableError,
        ),
    )


__all__ = [
    "ImportBusUnavailableError",
    "ImportUnavailableReason",
    "is_recoverable_gateway_error",
]
