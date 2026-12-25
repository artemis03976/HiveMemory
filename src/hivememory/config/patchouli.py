from pydantic import BaseModel, ConfigDict, Field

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


class AgentProfileStorageConfig(BaseModel):
    # 每份图纸是目录下的 <agent_id>.md；相对路径按工作目录（数据根）解析。
    root_dir: str = Field(default=".hivememory/agent_profiles")

    model_config = ConfigDict(extra="forbid")


class TopicStorageConfig(BaseModel):
    # 目录下每个话题一份 <topic_id>.jsonl，全库共用索引 index.db；相对路径按工作目录（数据根）解析。
    root_dir: str = Field(default=".hivememory/memory_library/topics")

    model_config = ConfigDict(extra="forbid")


class MemoryLibraryConfig(BaseModel):
    """书库中每个库的位置与介质参数；是否装配某个库由使用它的业务决定，这里不放开关。"""

    agent_profiles: AgentProfileStorageConfig = Field(default_factory=AgentProfileStorageConfig)
    topics: TopicStorageConfig = Field(default_factory=TopicStorageConfig)

    model_config = ConfigDict(extra="forbid")


class PatchouliConfig(BaseModel):
    # Patchouli 选用的模型；None 表示不使用 LLM。目前没有使用模型的能力，装配时不解析它。
    llm: ModelSelection | None = Field(
        default_factory=lambda: ModelSelection(temperature=0.3, max_tokens=32768)
    )
    storage: QdrantConfig = Field(default_factory=QdrantConfig)
    agent_profiles: AgentProfilesConfig = Field(default_factory=AgentProfilesConfig)
    topics: TopicsConfig = Field(default_factory=TopicsConfig)
    memory_library: MemoryLibraryConfig = Field(default_factory=MemoryLibraryConfig)

    model_config = ConfigDict(extra="forbid")
