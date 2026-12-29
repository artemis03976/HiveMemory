import os
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from hivememory.core.models.model_definition import ModelSelection


class QdrantConfig(BaseModel):
    host: str = Field(default="127.0.0.1")
    port: int = Field(default=6333)
    grpc_port: int = Field(default=6334)
    prefer_grpc: bool = Field(default=True)
    timeout: int = Field(default=60)
    startup_timeout_seconds: int = Field(default=30)
    api_key: str | None = Field(default=None)
    collection_name: str = Field(default="hivememory_main")
    distance_metric: str = Field(default="Cosine")
    on_disk_payload: bool = Field(default=False)

    model_config = ConfigDict(extra="forbid")


class AgentProfilesConfig(BaseModel):
    """Agent Profile 业务。"""

    # 是否装配图纸的创建、管理与解析，重启后生效。关闭时不访问图纸目录，已有文件留在原处；
    # 单份图纸能否用于执行由它自己的 enabled 决定。
    enabled: bool = Field(default=False)

    model_config = ConfigDict(extra="forbid")


class TopicsConfig(BaseModel):
    """话题业务。"""

    # 是否装配话题库并接收交互，重启后生效。关闭时不访问话题目录，已有话题留在原处。
    enabled: bool = Field(default=False)

    model_config = ConfigDict(extra="forbid")


class ShortTermConfig(BaseModel):
    """短期记忆：话题的进展。"""

    # 是否装配短期进展库，重启后生效。关闭时不访问它的数据库，已有进展留在原处。
    enabled: bool = Field(default=False)
    # 是否装配进展的写作：按给定范围取已有进展与这段原文，用 patchouli.llm 写成一条，重启后生效。
    # 需要同时启用话题与短期进展，缺任一项时装配报错；开启后才解析模型。与感知同时开启、并且周期
    # 检查开启时，自动写成全部还没有写的历史与新增原文，没有进展的长话题可能产生多次模型调用。
    generation_enabled: bool = Field(default=False)
    # 写一条进展时一次模型调用的时限（秒）。
    generation_timeout_seconds: float = Field(default=60, gt=0)

    model_config = ConfigDict(extra="forbid")


class MidTermConfig(BaseModel):
    """中期记忆：正式记忆的记录。"""

    # 是否装配中期记录库，重启后生效。关闭时不访问它的数据库，已有记忆留在原处。
    enabled: bool = Field(default=False)
    # 是否为记录库装配 Qdrant 检索索引，只在 enabled 时生效。撤下时不连接 Qdrant、不加载嵌入模型，
    # 记录照常读写；重新启用时按全部记录盘点，期间写入的记忆也能搜到。
    index_enabled: bool = Field(default=False)

    model_config = ConfigDict(extra="forbid")


class PerceptionConfig(BaseModel):
    """感知：发现话题中新增的原文，对照已写的进展，划出要写成进展的范围。"""

    # 是否开启进展规划，重启后生效。需要同时启用话题与短期进展，缺任一项时装配报错，不顺带启用它们；
    # 关闭时两库照常各自读取，只是不提供规划入口。
    enabled: bool = Field(default=False)
    # 一段原文的末轮之后停顿超过这么多秒，这一段就可以写成一条进展。
    progress_record_after_seconds: int = Field(default=1800, gt=0)
    # 一段原文的估算 token 超过这个量，就止于越过的这一轮。
    progress_record_after_tokens: int = Field(default=32768, gt=0)

    model_config = ConfigDict(extra="forbid")


class AgentProfileStorageConfig(BaseModel):
    # 每份图纸是目录下的 <agent_id>.md；相对路径按工作目录（数据根）解析。
    root_dir: str = Field(default=".hivememory/agent_profiles")

    model_config = ConfigDict(extra="forbid")


class TopicStorageConfig(BaseModel):
    # 目录下每个话题一份 <topic_id>.jsonl，全库共用索引 index.db；相对路径按工作目录（数据根）解析。
    root_dir: str = Field(default=".hivememory/memory_library/topics")

    model_config = ConfigDict(extra="forbid")


class ShortTermStorageConfig(BaseModel):
    # 进展库是一个 SQLite 文件，写入时旁边会有同名的日志文件；相对路径按工作目录（数据根）解析。
    db_path: str = Field(default=".hivememory/memory_library/short_term/progress.db")

    model_config = ConfigDict(extra="forbid")


class MidTermStorageConfig(BaseModel):
    # 记录库是一个 SQLite 文件，写入时旁边会有同名的日志文件；相对路径按工作目录（数据根）解析。
    db_path: str = Field(default=".hivememory/memory_library/mid_term/memories.db")

    model_config = ConfigDict(extra="forbid")


class MemoryLibraryConfig(BaseModel):
    """书库中每个库的位置与介质参数；是否装配某个库由使用它的业务决定，这里不放开关。"""

    agent_profiles: AgentProfileStorageConfig = Field(default_factory=AgentProfileStorageConfig)
    topics: TopicStorageConfig = Field(default_factory=TopicStorageConfig)
    short_term: ShortTermStorageConfig = Field(default_factory=ShortTermStorageConfig)
    mid_term: MidTermStorageConfig = Field(default_factory=MidTermStorageConfig)

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _keep_databases_apart(self) -> Self:
        # 话题目录归话题库独占，它会移除自己用不了的索引并从原文重建；正式库放进去就可能被当作索引。
        topics = _location(self.topics.root_dir)
        short = _database_files(self.short_term.db_path)
        mid = _database_files(self.mid_term.db_path)
        for name, files in (("短期进展库", short), ("中期记录库", mid)):
            if any(path == topics or topics in path.parents for path in files):
                raise ValueError(f"{name}不能放在话题库的目录里")
        if short & mid:
            raise ValueError("短期进展库与中期记录库的数据库及伴随文件不能使用同一个文件")
        return self


def _database_files(path: str) -> set[Path]:
    """SQLite 会自行创建和清理伴随文件，即使另一个库没有打开，也不能占用它的文件。"""
    database = _location(path)
    return {Path(f"{database}{suffix}") for suffix in ("", "-journal", "-wal", "-shm")}


def _location(path: str) -> Path:
    """按工作目录解析出的绝对路径，大小写按所在平台的文件系统规整；不访问文件系统。"""
    return Path(os.path.normcase(os.path.abspath(path)))


class PatchouliConfig(BaseModel):
    # Patchouli 选用的模型；None 表示不使用 LLM。只有开启了用到模型的能力（目前是进展的写作）时
    # 才在装配时解析它，否则模型名不在清单里也不影响装配。
    llm: ModelSelection | None = Field(
        default_factory=lambda: ModelSelection(temperature=0.3, max_tokens=32768)
    )
    storage: QdrantConfig = Field(default_factory=QdrantConfig)
    agent_profiles: AgentProfilesConfig = Field(default_factory=AgentProfilesConfig)
    topics: TopicsConfig = Field(default_factory=TopicsConfig)
    short_term: ShortTermConfig = Field(default_factory=ShortTermConfig)
    mid_term: MidTermConfig = Field(default_factory=MidTermConfig)
    perception: PerceptionConfig = Field(default_factory=PerceptionConfig)
    memory_library: MemoryLibraryConfig = Field(default_factory=MemoryLibraryConfig)

    model_config = ConfigDict(extra="forbid")
