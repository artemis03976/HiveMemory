"""MemoryLibrary：装配并持有各个 Store、统一管理它们开闭的书库。"""

from __future__ import annotations

from hivememory.config.patchouli import MemoryLibraryConfig
from hivememory.memory_library.agent_profiles.file_storage import FileAgentProfileStorage
from hivememory.memory_library.agent_profiles.store import AgentProfileStore


class MemoryLibrary:
    """Patchouli 的书库；构造出来时没有 Store，由装配者按启用的业务逐项添加。

    配置给出每个库的位置，是否添加由调用方决定。添加只在装配期间进行，同一种 Store 只有一个
    实例，重复添加是装配错误。

    图纸按次读写文件，没有需要保持打开的资源，因此开馆与闭馆目前不接触目录、文件或外部服务。
    开馆失败或被取消之后同样要闭馆，闭馆可以重复调用。
    """

    def __init__(self, config: MemoryLibraryConfig) -> None:
        self._config = config
        self._agent_profiles: AgentProfileStore | None = None

    def add_agent_profiles(self) -> AgentProfileStore:
        """添加图纸库，图纸保存在配置给出的目录；这里不访问目录。"""
        if self._agent_profiles is not None:
            raise RuntimeError("书库已经装配过 Agent Profile 库，不能重复添加")
        self._agent_profiles = AgentProfileStore(
            FileAgentProfileStorage(self._config.agent_profiles.root_dir)
        )
        return self._agent_profiles

    async def open(self) -> None:
        """开馆；完成之后存储才可以使用。"""

    async def close(self) -> None:
        """闭馆；调用前须先停止接收会使用存储的请求。"""


__all__ = ["MemoryLibrary"]
