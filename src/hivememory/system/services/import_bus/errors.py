"""Import Bus 的失败分类。

导入在交互写进话题时间线之后才确认。可重试的失败以 ``ImportBusUnavailableError`` 交回连接器，
连接器保留游标、按顺序稍后重发，原因区分：

- ``gateway_unavailable``：Gateway 整体抛出可恢复异常，这一轮还没有路由；
- ``capacity_rejected``：话题线程上未完成的操作已达上限，这一轮没有交出；
- ``topic_storage_unavailable``：话题存储读写失败、目录被占用或写入结果不明。这些故障与这一轮的
  内容无关，不能让连接器按服务器错误有限重试后放弃这一轮；
- ``apply_pending``：这一轮已经交给话题线程，等待到期。交出的操作仍会执行到底，重发时由时间线
  核对是否已经收下；没有可供轮询的任务；
- ``shutting_down``：服务正在关闭。

同一交互标识对应不同的交互是已经证实的输入冲突，原样以 ``TopicConflictError`` 交回（HTTP 422），
连接器记下拒绝后继续。与环境无关、重发也不会改变的失败（例如目标话题不存在）以
``ImportBusApplyFailedError`` 交回，连接器按服务器内部错误有限次重试后放弃这一轮。契约违约与
程序错误原样向上抛出。
"""

from __future__ import annotations

from typing import Literal

from hivememory.core.errors import (
    DomainError,
    ResourceUnavailableError,
    StorageOfflineError,
    StorageReadError,
    StorageWriteError,
)
from hivememory.core.protocol.gateway import GatewayTimeoutError
from hivememory.patchouli.contracts.errors import (
    InteractionAdmissionUnavailableError,
    InteractionApplyUnavailableError,
)

ImportUnavailableReason = Literal[
    "gateway_unavailable",
    "capacity_rejected",
    "topic_storage_unavailable",
    "apply_pending",
    "shutting_down",
]


class ImportBusUnavailableError(DomainError):
    """这次导入暂时无法完成，连接器保留游标并以同一轮次稍后重发；原因见模块说明。"""

    code = "import_bus.unavailable"

    def __init__(self, *, reason: ImportUnavailableReason) -> None:
        super().__init__(details={"reason": reason})


class ImportBusApplyFailedError(DomainError):
    """这一轮没有写成，失败与环境无关（例如提交指定的目标话题不存在）。

    重发不会改变结果，连接器按服务器内部错误有限次重试后放弃这一轮。
    """

    code = "import_bus.apply_failed"

    def __init__(self) -> None:
        super().__init__(details={})


def import_unavailable_reason(error: BaseException) -> ImportUnavailableReason | None:
    """可重试失败对应的原因；不属于可重试失败时为空。

    话题线程的拒绝与话题存储的故障先于 Gateway 判断：它们来自导入自己对话题的查询与提交，
    Gateway 读取候选话题失败时自行降级，不会把存储异常交到这里。
    """
    if isinstance(error, InteractionAdmissionUnavailableError):
        return (
            "shutting_down" if error.details["reason"] == "shutting_down" else "capacity_rejected"
        )
    if isinstance(error, InteractionApplyUnavailableError):
        return (
            "apply_pending"
            if error.details["reason"] == "wait_timeout"
            else ("topic_storage_unavailable")
        )
    if isinstance(error, ResourceUnavailableError):
        resource = error.details.get("resource")
        if resource == "topic_thread":
            reason = error.details.get("reason")
            return "shutting_down" if reason == "shutting_down" else "capacity_rejected"
        if resource == "topic_store":
            return "topic_storage_unavailable"
    if isinstance(error, (StorageReadError, StorageWriteError)):
        return "topic_storage_unavailable"
    if is_recoverable_gateway_error(error):
        return "gateway_unavailable"
    return None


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
    "ImportBusApplyFailedError",
    "ImportBusUnavailableError",
    "ImportUnavailableReason",
    "import_unavailable_reason",
    "is_recoverable_gateway_error",
]
