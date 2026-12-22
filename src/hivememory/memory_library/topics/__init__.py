"""话题时间线：话题先于第一轮交互独立建立，按给定归属追加已经封口的整轮交互，按原范围读回。

``TopicStore`` 是读写话题库的唯一入口，每次操作都给出 Workspace 归属；``TopicStoragePort`` 是它依赖的
存储端口。``FileTopicStorage`` 以文件实现端口：一个话题根目录下，每个 Workspace 一份只追加的原始记录与
一份可以重建的 SQLite 索引；``SingleTopicStorage`` 只用给定的一个目录，供离线工具使用。
"""

from hivememory.memory_library.topics.file_storage import FileTopicStorage, SingleTopicStorage
from hivememory.memory_library.topics.store import (
    RECENT_TOPICS_STAGE,
    TopicStoragePort,
    TopicStore,
)

__all__ = [
    "RECENT_TOPICS_STAGE",
    "FileTopicStorage",
    "SingleTopicStorage",
    "TopicStoragePort",
    "TopicStore",
]
