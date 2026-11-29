from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from hivememory.config.shared import ModelResidency
from hivememory.core.models.model_definition import ModelSelection

# ========== 存储 ==========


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


# ========== 感知 ==========


class SimpleSummaryWriterConfig(BaseModel):
    """按规则写折叠摘要，不调用模型；这时不写进展记录。"""

    type: Literal["simple"] = Field(default="simple")

    model_config = ConfigDict(extra="forbid")


class LLMSummaryWriterConfig(BaseModel):
    """用 ``patchouli.llm`` 的模型写折叠摘要与进展记录；没有配置模型时折叠摘要按规则写。"""

    type: Literal["llm"] = Field(default="llm")
    summary_timeout_seconds: float = Field(default=60, gt=0)

    model_config = ConfigDict(extra="forbid")


class PerceptionEngineConfig(BaseModel):
    fold_token_threshold: int = Field(default=32768, ge=1)
    fold_retain_recent_blocks: int = Field(default=2, ge=1)
    summary_writer: SimpleSummaryWriterConfig | LLMSummaryWriterConfig = Field(
        default_factory=SimpleSummaryWriterConfig,
        discriminator="type",
        description="折叠摘要与进展记录的写法：llm 或 simple",
    )

    model_config = ConfigDict(extra="forbid")


class MemoryPerceptionConfig(BaseModel):
    settle_after_seconds: int = Field(
        default=3600,
        description=(
            "话题停下多久后沉淀（秒）：按访问时间计（接收交互，或为写入预先确定话题），把上次"
            "沉淀之后的新交互交给记忆生成，话题仍留在话题池；重启后从读回时重新计时"
        ),
    )
    progress_record_after_seconds: int = Field(
        default=1800,
        gt=0,
        description=(
            "话题停下多久后写一条进展记录（秒）：与沉淀看同一个访问时间，自上一条以来有还没整理的"
            "交互时，以旧进展记录与这些交互的原文写出一段总结；比 settle_after_seconds 短，沉淀时"
            "通常已经写过一条"
        ),
    )
    progress_record_after_tokens: int = Field(
        default=8192,
        gt=0,
        description=(
            "还没整理的交互积了多少 token 后写一条进展记录：按各轮写入时的估算计，与"
            "progress_record_after_seconds 任一满足即写，连续进行、从不停下的话题因此也有进展记录；"
            "要小于 settle_after_tokens"
        ),
    )
    settle_after_tokens: int = Field(
        default=16384,
        gt=0,
        description=(
            "还没沉淀的交互积了多少 token 后沉淀：与 settle_after_seconds 任一满足即沉淀，话题仍留在"
            "话题池；不超过 engine.fold_token_threshold，折叠时还没沉淀、只剩摘要的部分因此少一些"
        ),
    )
    topic_dir: str = Field(
        default=".hivememory/topics",
        description=(
            "短期话题日志所在的目录，每个话题一个只追加的文件，话题因此跨过重启与崩溃；"
            "相对路径按工作目录解析"
        ),
    )
    max_resident_topics: int = Field(
        default=5,
        description=("每个 Workspace 同时驻留的话题数；建新话题时池满，最久没用的话题先沉淀再退役"),
    )
    engine: PerceptionEngineConfig = Field(default_factory=PerceptionEngineConfig)

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _volume_thresholds_within_fold(self) -> "MemoryPerceptionConfig":
        # 按量的阈值越小于折叠阈值，两次折叠之间按量写进展记录、沉淀的次数越多，折叠时还没整理或
        # 还没沉淀、只剩摘要的部分就越少；进展记录的更小，沉淀时通常已经写过一条。
        progress = self.progress_record_after_tokens
        settle = self.settle_after_tokens
        fold = self.engine.fold_token_threshold
        if not progress < settle <= fold:
            raise ValueError(
                "按量触发的阈值必须满足 progress_record_after_tokens < settle_after_tokens <= "
                f"engine.fold_token_threshold，当前为 {progress}、{settle}、{fold}"
            )
        return self


# ========== 生成 ==========


class ExtractorConfig(BaseModel):
    enabled: bool = Field(default=True)

    model_config = ConfigDict(extra="forbid")


class DeduplicatorConfig(BaseModel):
    enabled: bool = Field(default=True)
    high_similarity_threshold: float = Field(default=0.95)
    low_similarity_threshold: float = Field(default=0.75)
    content_similarity_threshold: float = Field(default=0.9)

    model_config = ConfigDict(extra="forbid")


class GenerationTranscriptConfig(BaseModel):
    """一轮交互材料的截断上限。

    只有单条外部工具结果按上限截断；思考、工具参数与一轮的全部条目原样渲染，
    不受任何总量上限约束。记忆生成视图、模型写的折叠摘要与逻辑块的 token 统计
    使用同一个上限，折叠阈值因此反映生成实际看到的材料。
    """

    max_result_chars: int = Field(default=800, ge=1, description="单条工具结果的字符上限")

    model_config = ConfigDict(extra="forbid")


class LibrarianConfig(BaseModel):
    """话题沉淀选馆长时的预算；一次性生成不使用。"""

    max_steps: int = Field(
        default=50,
        ge=1,
        description=(
            "一次沉淀中模型最多调用几次工具，按目录读回原文也算一次；用完时照常提交已暂存的记忆"
        ),
    )
    search_top_k: int = Field(default=5, ge=1, description="馆长每次检索最多返回的记忆条数")

    model_config = ConfigDict(extra="forbid")


class MemoryGenerationConfig(BaseModel):
    extractor: ExtractorConfig = Field(default_factory=ExtractorConfig)
    deduplicator: DeduplicatorConfig = Field(default_factory=DeduplicatorConfig)
    # 话题沉淀的生成方式：一次性生成更快，但写之前看不到本话题生成的记忆与库；
    # 馆长先查看两者再写，模型调用次数是一次性生成的数倍。
    settle_mode: Literal["one_shot", "librarian"] = Field(default="one_shot")
    librarian: LibrarianConfig = Field(default_factory=LibrarianConfig)
    transcript: GenerationTranscriptConfig = Field(default_factory=GenerationTranscriptConfig)
    queue_capacity: int = Field(default=128, ge=1)
    queue_max_concurrency: int = Field(default=2, ge=1)
    queue_timeout_seconds: float | None = Field(default=300.0, gt=0)
    # 主动生成（WRITE/UPDATE）取话题最近几个 block 与 fold_summary 作为材料；
    # 意图在本轮交互封口之前提交，当前一轮不在材料中。
    active_recent_blocks: int = Field(default=5, ge=0)

    model_config = ConfigDict(extra="forbid")


# ========== 检索 ==========

_FUSION_FINAL_TOP_K_REMOVED = (
    "融合配置不再支持 final_top_k：融合不再截取，最终条数在重排之后按"
    " retrieval.retriever.top_k 截取"
)


def _reject_removed_keys(data: Any, removed: dict[str, str]) -> Any:
    """检索配置段忽略未知字段；已删除的键若不显式拒绝，其设置会被静默丢弃。"""
    if isinstance(data, dict):
        for key, reason in removed.items():
            if key in data:
                raise ValueError(reason)
    return data


class ReciprocalRankFusionConfig(BaseModel):
    type: Literal["rrf"] = "rrf"
    rrf_k: int = Field(default=60)
    dense_weight: float = Field(default=1.0)
    sparse_weight: float = Field(default=1.0)

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _reject_final_top_k(cls, data: Any) -> Any:
        return _reject_removed_keys(data, {"final_top_k": _FUSION_FINAL_TOP_K_REMOVED})


class RetrievalModeConfig(BaseModel):
    dense_weight: float = Field(default=0.6)
    sparse_weight: float = Field(default=0.4)
    confidence_penalty_enabled: bool = Field(default=True)
    confidence_penalty_threshold: float = Field(default=0.6)
    confidence_penalty_factor: float = Field(default=0.5)
    vitality_boost_enabled: bool = Field(default=True)
    vitality_high_threshold: float = Field(default=80.0)
    vitality_high_factor: float = Field(default=1.2)
    vitality_low_threshold: float = Field(default=30.0)
    vitality_low_factor: float = Field(default=0.8)

    model_config = ConfigDict(extra="forbid")


class AdaptiveWeightedFusionConfig(BaseModel):
    type: Literal["adaptive"] = "adaptive"
    default_mode: str = Field(default="concept")
    debug_mode: RetrievalModeConfig = Field(
        default_factory=lambda: RetrievalModeConfig(dense_weight=0.3, sparse_weight=0.9)
    )
    concept_mode: RetrievalModeConfig = Field(
        default_factory=lambda: RetrievalModeConfig(
            dense_weight=0.8,
            sparse_weight=0.2,
            confidence_penalty_threshold=0.5,
            confidence_penalty_factor=0.7,
        )
    )
    timeline_mode: RetrievalModeConfig = Field(
        default_factory=lambda: RetrievalModeConfig(
            dense_weight=0.4, sparse_weight=0.3, confidence_penalty_factor=0.6
        )
    )
    brainstorm_mode: RetrievalModeConfig = Field(
        default_factory=lambda: RetrievalModeConfig(
            dense_weight=0.6,
            sparse_weight=0.1,
            confidence_penalty_enabled=False,
            vitality_boost_enabled=False,
        )
    )

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _reject_final_top_k(cls, data: Any) -> Any:
        return _reject_removed_keys(data, {"final_top_k": _FUSION_FINAL_TOP_K_REMOVED})


class RerankerConfig(BaseModel):
    enabled: bool = Field(default=True)
    model_name: str = Field(default="BAAI/bge-reranker-base")
    cache_dir: str | None = Field(default="data/model_cache")
    batch_size: int = Field(default=32, ge=1, description="一次送入重排模型的文本对数")
    top_k: int = Field(default=20)
    normalize_scores: bool = Field(default=True)
    residency: ModelResidency = Field(default="idle_unload", description="重排模型的驻留方式")
    idle_timeout_seconds: float = Field(
        default=600.0,
        gt=0,
        description="idle_unload 模式下，重排模型空闲多少秒后卸载",
    )

    model_config = ConfigDict(extra="forbid")


class DenseRetrieverConfig(BaseModel):
    type: Literal["dense"] = "dense"
    enabled: bool = Field(default=True)
    # 作为混合检索的一路时是召回条数；单独作为检索器时是检索结果的条数上限。
    top_k: int = Field(default=50, ge=1)
    # 分数阈值只作用于 Dense 召回：按原始 cosine 相似度粗筛，交给重排的即粗筛后的候选。
    score_threshold: float = Field(default=0.5)
    enable_time_decay: bool = Field(default=True)
    time_decay_days: int = Field(default=30)
    enable_confidence_boost: bool = Field(default=True)

    model_config = ConfigDict(extra="forbid")


class SparseRetrieverConfig(BaseModel):
    type: Literal["sparse"] = "sparse"
    enabled: bool = Field(default=True)
    # 作为混合检索的一路时是召回条数；单独作为检索器时是检索结果的条数上限。
    top_k: int = Field(default=50, ge=1)

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _reject_score_threshold(cls, data: Any) -> Any:
        # BM25 原始分没有上界，阈值依赖语料，Sparse 召回不设阈值。
        return _reject_removed_keys(
            data,
            {
                "score_threshold": "Sparse 召回配置不再支持 score_threshold：分数阈值只作用于 Dense 召回"
            },
        )


class HybridRetrieverConfig(BaseModel):
    type: Literal["hybrid"] = "hybrid"
    # 检索结果的条数上限：融合与重排之后截取，经 dense 阈值粗筛后可能更少。
    top_k: int = Field(default=5, ge=1)
    enable_parallel: bool = Field(default=True)
    dense: DenseRetrieverConfig = Field(default_factory=DenseRetrieverConfig)
    sparse: SparseRetrieverConfig = Field(default_factory=SparseRetrieverConfig)
    fusion: ReciprocalRankFusionConfig | AdaptiveWeightedFusionConfig = Field(
        default_factory=ReciprocalRankFusionConfig,
        discriminator="type",
    )

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _reject_score_threshold(cls, data: Any) -> Any:
        # 融合分数只反映名次或混合了不同尺度的原始分，不设阈值。
        return _reject_removed_keys(
            data,
            {
                "score_threshold": (
                    "Hybrid 检索配置不再支持 score_threshold：融合分数不设阈值，"
                    "阈值只作用于 dense 召回路径"
                )
            },
        )

    @model_validator(mode="after")
    def _require_a_recall_path(self) -> "HybridRetrieverConfig":
        if not self.dense.enabled and not self.sparse.enabled:
            raise ValueError("混合检索至少需要启用 dense 或 sparse 其中一路召回")
        return self


class MemoryRetrievalConfig(BaseModel):
    retriever: HybridRetrieverConfig | DenseRetrieverConfig | SparseRetrieverConfig = Field(
        default_factory=HybridRetrieverConfig,
        discriminator="type",
    )
    # 重排序是召回之后的独立阶段，适用于任意召回策略。
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _reject_retriever_level_reranker(cls, data: Any) -> Any:
        # 检索器配置忽略未知字段；旧位置若不显式拒绝，其设置会被静默丢弃。
        if isinstance(data, dict):
            retriever = data.get("retriever")
            if isinstance(retriever, dict) and "reranker" in retriever:
                raise ValueError(
                    "retrieval.retriever.reranker 已移至 retrieval.reranker，"
                    "重排序配置不再属于具体检索器"
                )
        return data


# ========== 生命周期 ==========


class VitalityCalculatorConfig(BaseModel):
    # 固有价值权重 (I)：作为抗衰减调制因子，λ_eff = λ * (2 - I)
    # 高价值记忆 (I=1.0) 衰减最慢，低价值记忆 (I=0.5) 衰减最快
    fact_weight: float = Field(default=0.9)
    # 资源记忆的真相在源头、会过时，不是最抗衰减的一类
    resource_weight: float = Field(default=0.8)
    reflection_weight: float = Field(default=0.7)
    user_profile_weight: float = Field(default=0.6)
    default_weight: float = Field(default=0.5)

    # 衰减基础系数 λ：D(t) = exp(-λ_eff * t), λ_eff = λ * (2 - I)
    decay_lambda: float = Field(default=0.01)

    # 访问加成对数曲线系数 (A 项)：A = access_boost_coef * log(1 + access_count)
    # 对数曲线自然饱和，无需硬上限；推荐 8.0~12.0
    access_boost_coef: float = Field(default=10.0)

    # 初始强度 V_0：固定高值，与 confidence 解耦
    base_vitality: float = Field(default=100.0)

    model_config = ConfigDict(extra="forbid")


class ReinforcementEngineConfig(BaseModel):
    enable_event_history: bool = Field(default=True)
    event_history_limit: int = Field(default=10000)
    citation_boost: float = Field(default=20.0)
    positive_feedback_boost: float = Field(default=50.0)
    negative_feedback_penalty: float = Field(default=-50.0)
    negative_confidence_multiplier: float = Field(default=0.5)

    model_config = ConfigDict(extra="forbid")


class ArchiverConfig(BaseModel):
    archive_dir: str = Field(default="data/archived")
    compression: bool = Field(default=True)

    model_config = ConfigDict(extra="forbid")


class GarbageCollectorConfig(BaseModel):
    low_watermark: float = Field(default=20.0)
    batch_size: int = Field(default=10)

    model_config = ConfigDict(extra="forbid")


class MemoryLifecycleConfig(BaseModel):
    vitality_calculator: VitalityCalculatorConfig = Field(default_factory=VitalityCalculatorConfig)
    reinforcement: ReinforcementEngineConfig = Field(default_factory=ReinforcementEngineConfig)
    archiver: ArchiverConfig = Field(default_factory=ArchiverConfig)
    garbage_collector: GarbageCollectorConfig = Field(default_factory=GarbageCollectorConfig)

    model_config = ConfigDict(extra="forbid")


# ========== Artifacts ==========


class ArtifactComponentConfig(BaseModel):
    enabled: bool = Field(default=True)

    model_config = ConfigDict(extra="forbid")


class ArtifactConfig(BaseModel):
    enabled: bool = Field(default=True)
    root_dir: str = Field(default=".hivememory/artifacts")
    max_inline_summary_chars: int = Field(default=500)

    interaction: ArtifactComponentConfig = Field(default_factory=ArtifactComponentConfig)
    memory: ArtifactComponentConfig = Field(default_factory=ArtifactComponentConfig)
    document: ArtifactComponentConfig = Field(default_factory=ArtifactComponentConfig)

    model_config = ConfigDict(extra="forbid")


# ========== Agent Profile ==========


class AgentProfilesConfig(BaseModel):
    root_dir: str = Field(
        default=".hivememory/agent_profiles",
        description=(
            "Agent Profile 文件的根目录，其下按 Workspace 分目录、一个 Profile 一个文件；"
            "相对路径按工作目录解析"
        ),
    )

    model_config = ConfigDict(extra="forbid")


# ========== 关停 ==========


class PatchouliShutdownConfig(BaseModel):
    pending_work_file: str = Field(
        default=".hivememory/pending_generation.json",
        description=(
            "关闭时保存还没执行的记忆生成工作的文件，下次启动时读回；相对路径按工作目录解析"
        ),
    )
    task_history_file: str = Field(
        default=".hivememory/memory_tasks.json",
        description=(
            "关闭时写入已结束的记忆生成任务的文件，下次启动时读回，任务列表因此不随重启"
            "清空；相对路径按工作目录解析"
        ),
    )
    task_history_retention_days: int = Field(
        default=7,
        ge=1,
        description="已结束的记忆生成任务自结束起保留的天数；条数另受最近 100 条限制",
    )

    model_config = ConfigDict(extra="forbid")


# ========== PatchouliConfig ==========


class PatchouliConfig(BaseModel):
    # Librarian 的模型：记忆提取、合并与话题折叠摘要共用。一次沉淀输出多条记忆，
    # 输出被截断时任务失败，因此输出上限较大。None 表示不使用 LLM：记忆提取以
    # No-Op 运行，话题折叠回退为规则摘要。
    llm: ModelSelection | None = Field(
        default_factory=lambda: ModelSelection(temperature=0.3, max_tokens=32768)
    )
    storage: QdrantConfig = Field(default_factory=QdrantConfig)
    perception: MemoryPerceptionConfig = Field(default_factory=MemoryPerceptionConfig)
    generation: MemoryGenerationConfig = Field(default_factory=MemoryGenerationConfig)
    lifecycle: MemoryLifecycleConfig = Field(default_factory=MemoryLifecycleConfig)
    retrieval: MemoryRetrievalConfig = Field(default_factory=MemoryRetrievalConfig)
    artifacts: ArtifactConfig = Field(default_factory=ArtifactConfig)
    agent_profiles: AgentProfilesConfig = Field(default_factory=AgentProfilesConfig)
    shutdown: PatchouliShutdownConfig = Field(default_factory=PatchouliShutdownConfig)

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _librarian_reads_progress_records(self) -> "PatchouliConfig":
        # 馆长按进展记录组成的目录读原文，进展记录只由用模型写折叠摘要的写作者写；折叠摘要不用
        # 模型时目录永远为空，馆长每一步都重发越来越长的整段材料。校验只看两项写法，不看有没有
        # 配置模型：没有模型时馆长与写进展记录的写作者都不装配，沉淀走一次性生成。
        settle_mode = self.generation.settle_mode
        summary_writer = self.perception.engine.summary_writer
        if settle_mode == "librarian" and not isinstance(summary_writer, LLMSummaryWriterConfig):
            raise ValueError(
                "generation.settle_mode 为 librarian 时 perception.engine.summary_writer.type "
                f"必须为 llm，当前为 {summary_writer.type}：馆长按进展记录读原文，进展记录只由 "
                "llm 的写作者写"
            )
        return self
