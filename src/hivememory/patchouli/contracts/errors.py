"""Patchouli 资源解析、话题沉淀与交互提交的公共错误。"""

from typing import Literal

from hivememory.core.errors import DomainError, WorkspaceDomainError


class ProfileResolutionError(WorkspaceDomainError):
    """已找到的 Agent Profile 文件不合格，或已被停用。

    这是对 Workspace 资源的受控拒绝，不是系统故障：任务进程按 Workspace 领域错误
    收口，流式错误与失败事件都给出本错误码，失败事件另带受约束的原因，不报成通用的
    系统错误。
    """

    code = "patchouli.profile.resolution_failed"

    def __init__(
        self,
        *,
        agent_alias: str,
        reason: Literal["invalid_config", "profile_disabled"],
    ) -> None:
        super().__init__(details={"agent_alias": agent_alias, "reason": reason})


class TopicSettleAdmissionError(DomainError):
    """Topic settle 材料未被 memory generation queue 接纳。"""

    code = "patchouli.topic.settle_rejected"


class TopicBusyError(DomainError):
    """同一话题的 lease 已被另一个操作持有（接收交互、沉淀或删除）。

    属于可重试的瞬态冲突：Interaction queue 将其分类为瞬态失败，手动 API
    投影为冲突响应，话题扫描与池满时腾位置据此跳过或改选候选。
    """

    code = "patchouli.topic.busy"


class InteractionAdmissionUnavailableError(DomainError):
    """交互没有交给话题线程：未完成的话题操作已达上限，或 Patchouli 正在停止接收。

    属于可重试的拒绝：这一轮没有被接管，调用方以同一 interaction_id 稍后重发即可，不会形成
    重复交互。
    """

    code = "patchouli.interaction.admission_unavailable"

    def __init__(self, *, reason: Literal["capacity_rejected", "shutting_down"]) -> None:
        super().__init__(details={"reason": reason})


class InteractionApplyUnavailableError(DomainError):
    """交互已经交给话题线程，但这次调用没能确认它写成。

    ``reason`` 为 ``wait_timeout`` 表示等待到期，交出的操作仍会执行到底；为
    ``storage_unavailable`` 表示话题存储读写失败或结果不明，``error_class`` 是存储异常的类名。
    两种都与这一轮的内容无关，调用方以同一 interaction_id 与同一交互重发，由时间线核对是否已经
    收下。
    """

    code = "patchouli.interaction.apply_unavailable"

    def __init__(
        self,
        *,
        reason: Literal["wait_timeout", "storage_unavailable"],
        error_class: str | None = None,
    ) -> None:
        super().__init__(details={"reason": reason, "error_class": error_class})
