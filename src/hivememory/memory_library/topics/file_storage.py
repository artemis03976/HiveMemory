"""话题库的文件存储：一个话题根目录下，每个 Workspace 一个目录。

物理上怎样分开保存只由本模块决定，使用方只给出完整的 Workspace 归属，不知道目录在哪里：

- 每个 Workspace 一个目录，目录名取完整归属的摘要。打开时仍以首条建立记录核对归属，目录名只用来定位，
  不能据此构造身份。目录第一次用到时打开，此后一直复用，直到关闭存储。
- 还没有建立过话题的 Workspace 没有自己的目录。读取时按空回答，不建目录、锁文件或索引；写下第一个话题时
  随它的建立记录建库。
- 首次建库失败而留下目录时，下一次用到按已有目录打开：首条建立记录已经写成就接着用，没有写成就以存储
  错误报告，不再尝试建库，也不覆盖这个目录。
- 话题根目录下直接留有旧版本按话题保存的日志时拒绝打开，不把它当作空库，也不读取、移动或改写这些文件。
- 列出建立过话题的 Workspace 时每次重新检查根目录，不缓存结果：已经打开的目录用打开时核实的归属，其余
  目录不打开索引，只读首条建立记录取得归属，并核对目录名正是这个归属的摘要。任何一个目录核对不了时整次
  失败，不交出缺了它的清单；已经打开的目录照常可用。

存储只在一个线程上使用：它打开的每个目录的 SQLite 连接都属于这个线程。
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Sequence
from pathlib import Path

from hivememory.core.errors import (
    ResourceUnavailableError,
    StorageReadError,
    WorkspaceMismatchError,
)
from hivememory.core.models import (
    InteractionMeasure,
    Topic,
    TopicInteraction,
    TopicOverview,
    WorkspaceIdentity,
)
from hivememory.memory_library.topics.directory import RECORDS_FILE, TopicDirectory
from hivememory.memory_library.topics.records import TopicMetadataUpdate
from hivememory.memory_library.topics.store import TopicStoragePort

logger = logging.getLogger(__name__)

# 旧版本在话题根目录下按话题保存的日志的后缀。
_LEGACY_LOG_SUFFIX = ".jsonl"
_DIRECTORY_NAME = re.compile(r"[0-9a-f]{32}")


def workspace_directory_name(workspace: WorkspaceIdentity) -> str:
    """一个 Workspace 的话题目录名：完整归属的摘要，打开时再以首条建立记录核对归属。"""
    identity = "\0".join((workspace.owner_user_id, workspace.workspace_key, workspace.workspace_id))
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]


class FileTopicStorage(TopicStoragePort):
    """话题存储端口的文件实现，在一个话题根目录下按 Workspace 分目录；规则见模块说明。"""

    def __init__(self, root: Path) -> None:
        self._root = root
        self._opened: dict[WorkspaceIdentity, TopicDirectory] = {}

    # ========== 打开与关闭 ==========

    def open(self) -> None:
        """检查根目录，留有旧版本的话题日志时以 ``StorageReadError`` 拒绝；各目录用到时才打开。"""
        _check_legacy_logs(self._root)

    def close(self) -> None:
        """逐个关闭索引与原始文件并释放目录锁；某个目录关闭失败时记下，继续关闭其余的目录。"""
        opened, self._opened = self._opened, {}
        for workspace, directory in opened.items():
            try:
                directory.close()
            except Exception:
                logger.warning(
                    "关闭话题库失败，继续关闭其余的库: reason=topic_store_close_failed, "
                    "workspace_id=%s",
                    workspace.workspace_id,
                    exc_info=True,
                )

    def list_workspaces(self) -> tuple[WorkspaceIdentity, ...]:
        """建立过话题的 Workspace，按目录名排列；任一目录核对不了归属时整次失败。"""
        if not self._root.is_dir():
            return ()
        opened = {workspace_directory_name(workspace): workspace for workspace in self._opened}
        workspaces = []
        for path in sorted(self._root.iterdir()):
            if not _is_topic_directory(path):
                continue
            workspace = opened.get(path.name)
            if workspace is None:
                workspace = _verified_workspace(path)
            workspaces.append(workspace)
        return tuple(workspaces)

    # ========== 话题 ==========

    def get_created_topic(self, workspace: WorkspaceIdentity, topic_id: str) -> Topic | None:
        directory = self._find(workspace)
        return None if directory is None else directory.get_created_topic(topic_id)

    def get_topics(
        self, workspace: WorkspaceIdentity, topic_ids: Sequence[str]
    ) -> tuple[TopicOverview, ...]:
        directory = self._find(workspace)
        return () if directory is None else directory.get_topics(topic_ids)

    def list_topics(
        self, workspace: WorkspaceIdentity
    ) -> tuple[tuple[TopicOverview, ...], str | None]:
        directory = self._find(workspace)
        return ((), None) if directory is None else directory.list_topics()

    def list_topics_changed_after(
        self, workspace: WorkspaceIdentity, interaction_id: str | None
    ) -> tuple[tuple[TopicOverview, ...], str | None]:
        directory = self._find(workspace)
        if directory is None:
            return (), None
        return directory.list_topics_changed_after(interaction_id)

    def write_topic(self, topic: Topic) -> None:
        workspace = topic.workspace_identity
        directory = self._find(workspace)
        if directory is None:
            # 建库失败时不登记，留下的目录下一次按已有目录打开。
            self._opened[workspace] = TopicDirectory.create(self._path_of(workspace), topic)
        else:
            directory.write(topic)

    def write_metadata(
        self, workspace: WorkspaceIdentity, topic_id: str, *, topic_title: str, topic_summary: str
    ) -> None:
        self._existing(workspace).write(
            TopicMetadataUpdate(
                topic_id=topic_id, topic_title=topic_title, topic_summary=topic_summary
            )
        )

    # ========== 时间线 ==========

    def get_interaction(
        self, workspace: WorkspaceIdentity, interaction_id: str
    ) -> TopicInteraction | None:
        directory = self._find(workspace)
        return None if directory is None else directory.get_interaction(interaction_id)

    def topic_of_interaction(self, workspace: WorkspaceIdentity, interaction_id: str) -> str | None:
        directory = self._find(workspace)
        return None if directory is None else directory.topic_of_interaction(interaction_id)

    def read_interactions(
        self, workspace: WorkspaceIdentity, topic_id: str, first: int, last: int
    ) -> tuple[TopicInteraction, ...]:
        return self._existing(workspace).read_interactions(topic_id, first, last)

    def read_measures(
        self, workspace: WorkspaceIdentity, topic_id: str, first: int, last: int
    ) -> tuple[InteractionMeasure, ...]:
        return self._existing(workspace).read_measures(topic_id, first, last)

    def write_interaction(self, workspace: WorkspaceIdentity, placed: TopicInteraction) -> None:
        self._existing(workspace).write(placed)

    # ========== 近期话题 ==========

    def recent_topic_ids(self, workspace: WorkspaceIdentity) -> tuple[str, ...]:
        directory = self._find(workspace)
        return () if directory is None else directory.recent_topic_ids()

    def save_recent_topic_ids(self, workspace: WorkspaceIdentity, topic_ids: Sequence[str]) -> None:
        self._existing(workspace).save_recent_topic_ids(topic_ids)

    # ========== 定位 ==========

    def _path_of(self, workspace: WorkspaceIdentity) -> Path:
        return self._root / workspace_directory_name(workspace)

    def _find(self, workspace: WorkspaceIdentity) -> TopicDirectory | None:
        """这个 Workspace 的目录，第一次用到时打开；还没有建立过话题时为 ``None``，什么也不建。

        目录残缺或归属不符时明确失败，不登记，下次用到时再试。
        """
        directory = self._opened.get(workspace)
        if directory is not None:
            return directory
        path = self._path_of(workspace)
        if not path.exists():
            return None
        directory = TopicDirectory.open(path, workspace)
        self._opened[workspace] = directory
        return directory

    def _existing(self, workspace: WorkspaceIdentity) -> TopicDirectory:
        """已有话题的 Workspace 的目录。"""
        directory = self._find(workspace)
        # 只用于已经存在的话题，它的目录就一定已经建立。
        assert directory is not None
        return directory


class SingleTopicStorage(FileTopicStorage):
    """只读写给定的一个目录，只服务给定的 Workspace，不在目录下另分子目录；供离线工具使用。

    ``open`` 时即打开目录并核对归属，目录缺失、残缺、已被占用或归属不符时失败，因此之后不会建库。
    ``create`` 要求目录尚不存在，写下第一个话题时在这里建库；``rebuild_index`` 要求打开时从原始记录
    重建索引。
    """

    def __init__(
        self,
        path: Path,
        workspace: WorkspaceIdentity,
        *,
        create: bool = False,
        rebuild_index: bool = False,
    ) -> None:
        super().__init__(path)
        self._workspace = workspace
        self._create = create
        self._rebuild_index = rebuild_index

    def open(self) -> None:
        if not self._create:
            self._opened[self._workspace] = TopicDirectory.open(
                self._root, self._workspace, rebuild_index=self._rebuild_index
            )
        elif self._root.exists():
            raise ValueError("topic store directory already exists")

    def list_workspaces(self) -> tuple[WorkspaceIdentity, ...]:
        return tuple(self._opened)

    @property
    def indexed_bytes(self) -> int:
        """索引已经连续覆盖的原始记录的字节数。"""
        return self._existing(self._workspace).indexed_bytes

    def _path_of(self, workspace: WorkspaceIdentity) -> Path:
        return self._root


def _check_legacy_logs(root: Path) -> None:
    if not root.is_dir():
        return
    legacy = [
        path.name for path in root.iterdir() if path.is_file() and path.suffix == _LEGACY_LOG_SUFFIX
    ]
    if legacy:
        logger.error(
            "话题根目录下留有旧版本的话题日志，拒绝按空库启动: "
            "reason=legacy_topic_logs, directory=%s, files=%d",
            root,
            len(legacy),
        )
        raise StorageReadError(
            details={"stage": "open", "reason": "legacy_topic_logs", "directory": str(root)}
        )


def _is_topic_directory(path: Path) -> bool:
    """根目录下的话题目录：名字形如归属摘要，或者其中有原始记录，被改过名的目录也不漏掉。"""
    return path.is_dir() and (
        _DIRECTORY_NAME.fullmatch(path.name) is not None or (path / RECORDS_FILE).is_file()
    )


def _verified_workspace(path: Path) -> WorkspaceIdentity:
    """还没打开的目录：从首条建立记录读出归属，并核对目录名正是它的摘要；目录名只用来定位。"""
    try:
        workspace = TopicDirectory.read_workspace(path)
        if workspace_directory_name(workspace) != path.name:
            raise WorkspaceMismatchError(
                details={"resource": "topic_store", "reason": "directory_name_mismatch"}
            )
    except (StorageReadError, WorkspaceMismatchError, ResourceUnavailableError) as error:
        logger.warning(
            "话题库目录核对不了归属，本次枚举失败: reason=topic_directory_unverified, "
            "directory=%s, error_class=%s",
            path.name,
            type(error).__name__,
        )
        raise
    return workspace


__all__ = ["FileTopicStorage", "SingleTopicStorage", "workspace_directory_name"]
