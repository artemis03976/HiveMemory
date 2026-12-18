"""共享资源、Memory 输入与进程内资产错误。"""

from typing import TYPE_CHECKING

from .base import WorkspaceDomainError

if TYPE_CHECKING:
    from pydantic import ValidationError


class InvalidMemoryFieldError(ValueError):
    """调用方提交的 Memory 字段取值不满足领域模型约束。

    只用于把"输入不合法"与程序错误区分开：由接收外部输入的构造/编辑点
    包装模型校验错误后抛出，HTTP 入口据此返回 422，而不是 500。
    """

    @classmethod
    def from_validation_error(cls, exc: "ValidationError") -> "InvalidMemoryFieldError":
        """取第一个校验错误的字段路径与原因，生成面向调用方的消息。"""
        first = exc.errors()[0]
        field = ".".join(str(part) for part in first["loc"]) or exc.title
        return cls(f"字段 {field} 取值不合法: {first['msg']}")


class AssetNotFoundError(WorkspaceDomainError):
    """当前作用域内不存在指定 WorkspaceAsset。"""

    code = "workspace.asset.not_found"


class AssetExpiredError(WorkspaceDomainError):
    """WorkspaceAsset 引用已随进程内运行时失效。"""

    code = "workspace.asset.expired"


class AssetNotReadyError(WorkspaceDomainError):
    """WorkspaceAsset 尚未达到 READY 状态。"""

    code = "workspace.asset.not_ready"


class AssetFailedError(WorkspaceDomainError):
    """WorkspaceAsset 的必要表示生成失败。"""

    code = "workspace.asset.failed"


class AssetRemovedError(WorkspaceDomainError):
    """WorkspaceAsset 已被逻辑删除。"""

    code = "workspace.asset.removed"


class StaleAssetResultError(WorkspaceDomainError):
    """解析结果携带的 revision 或 operation token 已过期。"""

    code = "workspace.asset.stale_result"


class AssetOperationConflictError(WorkspaceDomainError):
    """同一幂等操作使用了不一致的输入。"""

    code = "workspace.asset.operation_conflict"


class ResourceNotFoundError(WorkspaceDomainError):
    """当前 Workspace 作用域内不存在目标资源。"""

    code = "workspace.resource.not_found"


class InvalidAgentProfileError(WorkspaceDomainError):
    """Agent Profile 的标识或字段不满足要求。

    保存时据此拒绝写入；读取时列出会跳过这个文件，按 agent_id 读取则显式失败。
    ``details["reason"]``：``invalid_agent_id``（标识不能做文件名或是保留名）、
    ``missing_frontmatter``、``invalid_frontmatter``（不是 YAML 映射）、
    ``unknown_field``、``invalid_value``、``unreadable``（文件读不出）。
    """

    code = "workspace.agent_profile.invalid"


class AgentProfileExistsError(WorkspaceDomainError):
    """新建 Agent Profile 时同名的 Profile 已经存在；agent_id 创建后不可改，新建不覆盖。"""

    code = "workspace.agent_profile.exists"


class ResourceNotVisibleError(WorkspaceDomainError):
    """资源存在但当前 Actor 未通过可见性授权。

    与 ``ResourceNotFoundError`` 有意区分：调用方（如 MTP adapter）可
    按既有契约把两者合并呈现，但边界语义必须可分别判断。
    """

    code = "workspace.resource.not_visible"


class ResourceUnavailableError(WorkspaceDomainError):
    """资源 provider 暂时不可用；不代表资源不存在或被拒绝。"""

    code = "workspace.resource.unavailable"


class MemoryMergeAbortedError(WorkspaceDomainError):
    """合并的读取、条件、版本或模型输出不满足要求；reason 区分拒绝原因。"""

    code = "workspace.memory.merge_aborted"


class MemoryUpdateBaseChangedError(WorkspaceDomainError):
    """UPDATE 的基础记忆在修订期间被修改，且改到了编辑集引用的原文：编辑集无法重放到当前版本，
    修订不写回。"""

    code = "workspace.memory.update_base_changed"


class TopicConflictError(WorkspaceDomainError):
    """话题或交互已经以不同的内容保存过，这次写入不改变已有的记录。

    ``details["reason"]``：

    - ``initial_metadata_differs``：重复建立话题时，初始请求得出的标题与摘要和建立记录不同；
    - ``metadata_changed``：更新元信息时，调用方上次读到的标题与摘要已经不是当前值；
    - ``interaction_differs``：同一交互标识下的内容与首次交付的不同，首次交付的记录保留；
    - ``progress_not_contiguous``：要追加的进展没有紧接已存的末条（编号不是下一个，或范围不从
      末条的末轮之后开始），``details["recorded_until"]`` 是已存末条的末轮位置，没有条目时为 0；
    - ``progress_timeline_mismatch``：接续处那一轮在话题时间线上的交互标识或末事件序号与末条记下的
      原文依据不符，话题原文与短期库对不上。
    """

    code = "workspace.topic.conflict"


class MemoryAliasConflictError(WorkspaceDomainError):
    """同一 Workspace 中期库内的 Memory alias 唯一性不变量被破坏。

    alias 是 Memory 与 Agent Profile 的 actor 面向身份，也是派生缓存
    ``(WorkspaceIdentity, alias)`` 资源 key 的唯一性前提。
    ``details["reason"]`` 区分三种来源：

    - ``alias_occupied``：alias 已被同 Workspace 的其他活跃 Memory 占用（写入前
      校验发现，或记录系统的唯一约束拒绝了并发写入与复活），本次提交不产生任何
      canonical 写入；
    - ``alias_reserved``：alias 以话题句柄的前缀 ``topic:`` 开头，读取会把它
      当成话题句柄，同样不产生写入；
    - ``alias_candidates_exhausted``：生成侧消歧后缀全部被占用。
    """

    code = "workspace.memory.alias_conflict"


__all__ = [
    "InvalidMemoryFieldError",
    "AssetNotFoundError",
    "AssetExpiredError",
    "AssetNotReadyError",
    "AssetFailedError",
    "AssetRemovedError",
    "StaleAssetResultError",
    "AssetOperationConflictError",
    "ResourceNotFoundError",
    "InvalidAgentProfileError",
    "AgentProfileExistsError",
    "ResourceNotVisibleError",
    "ResourceUnavailableError",
    "MemoryAliasConflictError",
    "TopicConflictError",
    "MemoryMergeAbortedError",
    "MemoryUpdateBaseChangedError",
]
