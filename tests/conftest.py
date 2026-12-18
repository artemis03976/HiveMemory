"""
HiveMemory 测试共享 Fixtures

提供跨测试文件的共享 fixtures。
"""

import os
from pathlib import Path

# Qdrant/FastEmbed 导入时会初始化 ONNX Runtime 的原生遥测；必须在收集前
# 禁用，避免其 SDK 把内存缓存的会话旁文件写成工作目录里的 :memory:.ses。
os.environ["ORT_DISABLE_TELEMETRY"] = "1"

from unittest.mock import patch

import pytest

from hivememory.config import app as config_app
from hivememory.config.app import HiveMemoryConfig
from hivememory.config.patchouli import (
    ArchiverConfig,
    MemoryPerceptionConfig,
    PatchouliShutdownConfig,
    RecordStoreConfig,
    ShortTermConfig,
)
from hivememory.config.workspace import WorkspaceWriteIntentsConfig
from hivememory.i18n import set_language
from hivememory.patchouli.runtime.core import PatchouliRuntime
from hivememory.system.model_registry import ModelRegistry
from hivememory.workspace.intents import WriteIntentRegistry

# 本机的个人覆盖文件：与仓库中的 configs/config.yaml 同目录，不受版本控制。
_PERSONAL_OVERRIDES = config_app.get_default_config_file_path().with_name("config.local.yaml")

# ========== Pytest Fixtures ==========


@pytest.fixture(autouse=True)
def reset_i18n_language_between_tests():
    """防止进程级 i18n 状态在测试之间泄漏。"""
    set_language("zh")
    yield
    set_language("zh")


@pytest.fixture(autouse=True)
def isolate_personal_config(monkeypatch, tmp_path_factory):
    """测试不读写本机的个人配置与数据，结果不随这台机器保存过的设置变化。

    - 主配置的覆盖文件：未指定主配置路径时改到不存在的位置；以 HIVEMEMORY_CONFIG_PATH
      指定了主配置的测试仍使用它旁边的覆盖文件。
    - 默认路径的模型注册表：改到每个测试自己的临时目录，从随仓库发布的模板生成。
    - Claude Code 的用户设置：插件服务代为安装时会改写它，改到每个测试自己的临时目录。
    - 关闭时写盘的三份文件（保存的生成工作、生成任务历史、写入句柄登记）、话题日志的目录、
      短期库、中期记忆的记录系统与旧版本的冷归档目录：默认路径相对工作目录，从仓库根运行测试时会写进
      本机开发实例的数据、被下一次真实启动读回，或把本机的旧归档迁进测试的记录系统；改到每个
      测试自己的临时目录，指定了路径的测试照旧。
    """
    absent_overrides = tmp_path_factory.getbasetemp() / "no-personal-config" / "config.local.yaml"
    resolve_overrides = config_app.get_local_config_file_path

    def local_overrides_path():
        path = resolve_overrides()
        return absent_overrides if path == _PERSONAL_OVERRIDES else path

    registry_dirs = []

    def model_registry_path():
        if not registry_dirs:
            registry_dirs.append(tmp_path_factory.mktemp("models"))
        return registry_dirs[0] / "models.yaml"

    shutdown_dirs = []

    def isolated(resolve, default: Path):
        """默认路径改到本测试的临时目录，其他路径照旧。"""

        def path(owner):
            resolved = resolve(owner)
            if resolved != default:
                return resolved
            if not shutdown_dirs:
                shutdown_dirs.append(tmp_path_factory.mktemp("shutdown-files"))
            return shutdown_dirs[0] / default.name

        return property(path)

    shutdown_config = PatchouliShutdownConfig()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path_factory.mktemp("claude-config")))
    monkeypatch.setattr(config_app, "get_local_config_file_path", local_overrides_path)
    monkeypatch.setattr(ModelRegistry, "_default_path", staticmethod(model_registry_path))
    monkeypatch.setattr(
        PatchouliRuntime,
        "saved_generation_path",
        isolated(
            PatchouliRuntime.saved_generation_path.fget, Path(shutdown_config.pending_work_file)
        ),
    )
    monkeypatch.setattr(
        PatchouliRuntime,
        "task_history_path",
        isolated(PatchouliRuntime.task_history_path.fget, Path(shutdown_config.task_history_file)),
    )
    monkeypatch.setattr(
        PatchouliRuntime,
        "topic_dir",
        isolated(PatchouliRuntime.topic_dir.fget, Path(MemoryPerceptionConfig().topic_dir)),
    )
    monkeypatch.setattr(
        PatchouliRuntime,
        "record_store_path",
        isolated(PatchouliRuntime.record_store_path.fget, Path(RecordStoreConfig().db_path)),
    )
    monkeypatch.setattr(
        PatchouliRuntime,
        "short_term_path",
        isolated(PatchouliRuntime.short_term_path.fget, Path(ShortTermConfig().db_path)),
    )
    monkeypatch.setattr(
        PatchouliRuntime,
        "legacy_archive_dir",
        isolated(PatchouliRuntime.legacy_archive_dir.fget, Path(ArchiverConfig().archive_dir)),
    )
    monkeypatch.setattr(
        WriteIntentRegistry,
        "record_file",
        isolated(
            WriteIntentRegistry.record_file.fget,
            Path(WorkspaceWriteIntentsConfig().record_file),
        ),
    )


@pytest.fixture
def mock_env():
    """
    提供一个干净的环境变量上下文

    使用 patch.dict 确保测试期间的环境变量更改不会影响其他测试或系统。
    """
    with patch.dict(os.environ):
        yield os.environ


@pytest.fixture
def test_config(mock_env):
    """
    提供测试用的 HiveMemoryConfig 实例

    强制忽略本地配置文件，使用默认值。
    """
    # 指向不存在的配置文件路径，确保只使用默认值和环境变量
    mock_env["HIVEMEMORY_CONFIG_PATH"] = "non_existent_config_for_test.yaml"
    return HiveMemoryConfig()
