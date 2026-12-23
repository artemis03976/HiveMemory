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


class PatchouliConfig(BaseModel):
    # Patchouli 选用的模型；None 表示不使用 LLM。目前没有使用模型的能力，装配时不解析它。
    llm: ModelSelection | None = Field(
        default_factory=lambda: ModelSelection(temperature=0.3, max_tokens=32768)
    )
    storage: QdrantConfig = Field(default_factory=QdrantConfig)

    model_config = ConfigDict(extra="forbid")
