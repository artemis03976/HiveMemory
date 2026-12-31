"""一份数据集的实验目录：清单、话题库的位置，以及 Lab 在目录上独立装配的 Patchouli。

```text
<root>/
  manifest.json   来源、实验归属，导入完成后加上来源话题到实际话题的对应与最大接收时刻
  topics/         正式话题库，只由话题库占用，多次实验顺序共用
  runs/<run>/     一次运行的记录、正式进展库与每次尝试的用量
```

一份数据集用一个只属于它的 ``WorkspaceIdentity``，首次导入时生成并写进清单。库只建在调用方明确
指定的目录里；读取旧实验之前先核对清单和所需的库都在，不让开馆替缺失的库建一座空库。
"""

from __future__ import annotations

import hashlib
import os
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from hivememory.components.bus.async_bus import AsyncSystemBus
from hivememory.components.bus.global_bus import GlobalSystemBus
from hivememory.config.patchouli import PatchouliConfig, PerceptionConfig
from hivememory.core.models import WorkspaceIdentity
from hivememory.core.models.model_definition import ModelSelection
from hivememory.patchouli.system import PatchouliSystem
from hivememory_lab.replay.sample import REPLAY_MARKER

if TYPE_CHECKING:
    from hivememory.infrastructure.llm.base import BaseLLMService, LLMRequestParams

MANIFEST_NAME = "manifest.json"
TOPICS_DIR_NAME = "topics"
RUNS_DIR_NAME = "runs"


class ExperimentError(Exception):
    """实验目录或清单不满足这次命令的前提。"""


class ImportedTopics(BaseModel):
    """导入完成时写下的结果：来源话题到实际话题的对应（按首次交付的先后）与各轮最大的接收时刻。"""

    topic_ids: dict[str, str]
    latest_received_at: float = Field(allow_inf_nan=False)

    model_config = ConfigDict(frozen=True, extra="forbid")


class Manifest(BaseModel):
    """实验目录的清单：样本从哪里来、归谁，以及导入是否已经完成。

    ``imported`` 为空表示导入还没有完成，可以从头重交同一份输入；写下之后输入冻结。
    """

    source_name: str
    source_sha256: str
    owner: WorkspaceIdentity
    imported: ImportedTopics | None = None

    model_config = ConfigDict(frozen=True, extra="forbid")

    def imported_topics(self) -> ImportedTopics:
        """导入完成之后的对应与时刻；还没有完成时拒绝。"""
        if self.imported is None:
            raise ExperimentError("import has not completed; run import again with the same source")
        return self.imported


class Experiment:
    """调用方指定的一个实验目录；只读写清单，库由各自的 Store 在开馆时打开。"""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.manifest_path = root / MANIFEST_NAME
        self.topics_dir = root / TOPICS_DIR_NAME

    def begin_import(self, source_name: str, source_sha256: str) -> Manifest:
        """取得这次导入使用的清单。

        首次导入要求目录不存在或为空，写下来源与新生成的实验归属；清单已在、导入未完成时核对来源摘要，
        沿用原来的归属；导入已经完成时拒绝。
        """
        if self.manifest_path.exists():
            manifest = self.read_manifest()
            if manifest.imported is not None:
                raise ExperimentError("import already completed; the input is frozen")
            if manifest.source_sha256 != source_sha256:
                raise ExperimentError("source differs from the interrupted import")
            return manifest
        if self.root.exists() and any(self.root.iterdir()):
            raise ExperimentError(f"not an empty directory: {self.root}")
        workspace = f"{REPLAY_MARKER}-{uuid4()}"
        manifest = Manifest(
            source_name=source_name,
            source_sha256=source_sha256,
            owner=WorkspaceIdentity(
                owner_user_id=REPLAY_MARKER, workspace_key=workspace, workspace_id=workspace
            ),
        )
        self.write_manifest(manifest)
        return manifest

    def read_manifest(self) -> Manifest:
        if not self.manifest_path.is_file():
            raise ExperimentError(f"no manifest in {self.root}")
        return Manifest.model_validate_json(self.manifest_path.read_bytes())

    def write_manifest(self, manifest: Manifest) -> None:
        """先写临时文件再替换，中断时留下的仍是上一份完整的清单。"""
        self.root.mkdir(parents=True, exist_ok=True)
        partial = self.manifest_path.with_suffix(".tmp")
        partial.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
        os.replace(partial, self.manifest_path)

    def require_topics(self) -> None:
        """话题目录必须已经存在；开馆会为缺失的目录建一座空库。"""
        if not self.topics_dir.is_dir():
            raise ExperimentError(f"topic library missing: {self.topics_dir}")

    def run_dir(self, name: str) -> Path:
        """一次运行在 ``runs/`` 下的子目录；运行名只能是一级目录名。"""
        if not name or name in (".", "..") or Path(name).name != name:
            raise ExperimentError(f"run name must be a single directory name: {name!r}")
        return self.root / RUNS_DIR_NAME / name

    def config(
        self,
        *,
        topics: bool = True,
        progress_db: Path | None = None,
        perception: PerceptionConfig | None = None,
        model: ModelSelection | None = None,
        timeout_seconds: float | None = None,
    ) -> PatchouliConfig:
        """按这次命令要用的能力装配：``topics`` 决定是否打开本实验目录的话题库，给出位置时装配那座
        进展库，给出感知段时开启规划，给出模型选择与写作时限时开启单条写作。不请求周期检查。"""
        library: dict[str, Any] = {"topics": {"root_dir": str(self.topics_dir)}}
        sections: dict[str, Any] = {"llm": None, "topics": {"enabled": topics}}
        short_term: dict[str, Any] = {}
        if progress_db is not None:
            library["short_term"] = {"db_path": str(progress_db)}
            short_term["enabled"] = True
        if perception is not None:
            sections["perception"] = {**perception.model_dump(), "enabled": True}
        if model is not None:
            if timeout_seconds is None:
                raise ValueError("writing needs a timeout")
            sections["llm"] = model.model_dump()
            short_term.update(generation_enabled=True, generation_timeout_seconds=timeout_seconds)
        if short_term:
            sections["short_term"] = short_term
        return PatchouliConfig.model_validate({**sections, "memory_library": library})


def file_sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


class ReplayClock:
    """实验时钟：每次取时返回 ``current``，由交付方在每轮交付之前设定。"""

    def __init__(self, current: float = 0.0) -> None:
        self.current = current

    def __call__(self) -> float:
        return self.current


@asynccontextmanager
async def running(
    config: PatchouliConfig,
    *,
    clock: Callable[[], float] = time.time,
    llm: BaseLLMService | None = None,
    resolve: Callable[[ModelSelection], LLMRequestParams] | None = None,
) -> AsyncIterator[AsyncSystemBus]:
    """按配置启动一次独立的 Patchouli，交出它的局部总线；请求退出之后停机，取消照常传播。

    全局总线只为这一次运行新建，没有其他使用方。模型服务与解析只在开启写作时给出，由调用方建立与
    收尾。
    """
    system = PatchouliSystem(
        config=config,
        global_bus=GlobalSystemBus(),
        clock=clock,
        llm_service=llm,
        resolve_model=resolve,
    )
    await system.start()
    try:
        yield system.local_bus
    finally:
        await system.stop()


__all__ = [
    "Experiment",
    "ExperimentError",
    "ImportedTopics",
    "Manifest",
    "ReplayClock",
    "file_sha256",
    "running",
]
