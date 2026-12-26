"""Import Bus HTTP API 的 请求模型。"""

from pydantic import Field

from hivememory.system.services.import_bus import ImportedTurn


class ImportTurnRequest(ImportedTurn):
    """导入一轮已结束交互的完整记录；请求模型拒绝未知字段。

    ``agent_id`` 是连接器所代表的具体 Agent，只作为认证声明使用，不进入
    导入记录；缺失或为保留的 ``system`` 时由声明解析返回 400，因此这里
    不设为必填。
    """

    agent_id: str | None = Field(
        default=None,
        description="连接器所代表的具体 Agent ID；缺失或为 system 时返回 400",
    )

    def to_imported_turn(self) -> ImportedTurn:
        """去掉认证声明，交出只含导入内容的记录。

        字段已随请求完成校验，这里直接复用，不对可能很大的请求体再校验一遍。
        """
        return ImportedTurn.model_construct(
            **{name: getattr(self, name) for name in ImportedTurn.model_fields}
        )


__all__ = ["ImportTurnRequest"]
