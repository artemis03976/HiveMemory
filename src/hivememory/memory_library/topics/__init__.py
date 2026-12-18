"""话题时间线：话题先于第一轮交互独立建立，按给定归属追加已经封口的整轮交互，按原范围读回。

每个 Workspace 一份只追加的原始记录与一份可以重建的 SQLite 索引，``TopicStore`` 是一份库唯一的读写
入口；``TopicStores`` 管理一个话题根目录下各 Workspace 的库：打开、首次建库、列出与关闭。
"""

from hivememory.memory_library.topics.store import TopicStore
from hivememory.memory_library.topics.stores import TopicStores

__all__ = ["TopicStore", "TopicStores"]
