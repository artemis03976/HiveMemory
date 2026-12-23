"""MemoryLibrary：统一管理 Store 开闭的书库。"""

from __future__ import annotations


class MemoryLibrary:
    """Patchouli 的书库。

    目前没有 Store，开馆与闭馆不接触目录、文件或外部服务。开馆失败或被取消之后同样要闭馆，
    闭馆可以重复调用。
    """

    async def open(self) -> None:
        """开馆；完成之后存储才可以使用。"""

    async def close(self) -> None:
        """闭馆；调用前须先停止接收会使用存储的请求。"""


__all__ = ["MemoryLibrary"]
