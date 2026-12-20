"""运行时配置段：全局维护调度器（含各维护任务周期）与运行时事件总线。"""

from pydantic import BaseModel, ConfigDict, Field


class MaintenanceTasksConfig(BaseModel):
    # 感知的周期检查：在话题池之外发现话题新增的交互，按感知配置的 progress_record_after_* 划出进展
    # 范围交给短期记忆。只在短期记忆可写时注册；关闭时不自动发现，短期记忆不产生新任务。两项都在重启后
    # 生效。
    perception_scan_interval_seconds: float = Field(default=30.0)
    enable_perception_scan: bool = Field(default=True)
    lifecycle_gc_interval_hours: int = Field(default=24)
    enable_lifecycle_gc: bool = Field(default=True)
    # 检查 idle_unload 推理模型是否空闲超时；空闲时限由各模型配置决定。
    model_idle_unload_interval_seconds: float = Field(default=60.0)
    enable_model_idle_unload: bool = Field(default=True)

    model_config = ConfigDict(extra="forbid")


class SchedulerConfig(BaseModel):
    tick_seconds: float = Field(default=1.0)
    shutdown_wait_seconds: float = Field(default=5.0)
    tasks: MaintenanceTasksConfig = Field(default_factory=MaintenanceTasksConfig)

    model_config = ConfigDict(extra="forbid")


class RuntimeEventsConfig(BaseModel):
    enabled: bool = Field(default=True)
    buffer_size: int = Field(default=1000)
    subscriber_queue_size: int = Field(default=100)

    model_config = ConfigDict(extra="forbid")


__all__ = [
    "MaintenanceTasksConfig",
    "RuntimeEventsConfig",
    "SchedulerConfig",
]
