"""按 Workspace 分开的话题库：一个话题根目录下，每个 Workspace 一份 ``TopicStore``。

物理上怎样分库只由本模块决定，调用方只按完整的 Workspace 归属要库，不知道目录在哪里：

- 每个 Workspace 一个目录，目录名取完整归属的摘要。打开时仍以首条建立记录核对归属，目录名只用来定位，
  不能据此构造身份。
- 还没有建立过话题的 Workspace 没有自己的目录。要它的库时回答没有，不建目录、锁文件或索引；第一次新开
  话题时随这个话题的首条建立记录建库。
- 首次建库失败而留下目录时，下一次要库按已有目录打开：首条建立记录已经写成就接着用，没有写成就以存储
  错误报告，不再尝试建库，也不覆盖这个目录。
- 话题根目录下直接留有旧版本按话题保存的日志时拒绝使用这个根目录，不把它当作空库，也不读取、移动或
  改写这些文件。
- 列出建过的库时每次重新检查根目录，不缓存结果：已经打开的库用打开时核实的归属，其余目录不打开索引，
  只读首条建立记录取得归属，并核对目录名正是这个归属的摘要。任何一个目录核对不了时整次失败，不交出
  缺了它的清单；已经打开的库照常可用。

和 ``TopicStore`` 一样，``TopicStores`` 只在一个线程上使用：它打开的每份库的 SQLite 连接都属于这个线程。
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
from collections.abc import Callable
from pathlib import Path

from hivememory.core.errors import (
    ResourceUnavailableError,
    StorageReadError,
    WorkspaceMismatchError,
)
from hivememory.core.models import WorkspaceIdentity
from hivememory.memory_library.topics.store import RECORDS_FILE, TopicStore

logger = logging.getLogger(__name__)

# 旧版本在话题根目录下按话题保存的日志的后缀。
_LEGACY_LOG_SUFFIX = ".jsonl"
_DIRECTORY_NAME = re.compile(r"[0-9a-f]{32}")


def workspace_directory_name(workspace: WorkspaceIdentity) -> str:
    """一个 Workspace 的话题目录名：完整归属的摘要，打开时再以首条建立记录核对归属。"""
    identity = "\0".join((workspace.owner_user_id, workspace.workspace_key, workspace.workspace_id))
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]


class TopicStores:
    """一个话题根目录下各 Workspace 的话题库：打开、首次建库、列出与关闭，规则见模块说明。

    构造时检查根目录，留有旧版本的话题日志时以 ``StorageReadError`` 拒绝。
    """

    def __init__(self, root: Path, *, clock: Callable[[], float] = time.time) -> None:
        self._root = root
        self._clock = clock
        self._opened: dict[WorkspaceIdentity, TopicStore] = {}
        _check_legacy_logs(root)

    def open(self, workspace: WorkspaceIdentity) -> TopicStore | None:
        """这个 Workspace 的话题库；还没有建立过话题时为 ``None``，什么也不建。

        目录残缺或归属不符时 ``TopicStore.open`` 明确失败，不覆盖目录，下次要库时再试。
        """
        store = self._opened.get(workspace)
        if store is not None:
            return store
        directory = self._root / workspace_directory_name(workspace)
        if not directory.exists():
            return None
        store = TopicStore.open(directory, workspace, clock=self._clock)
        self._opened[workspace] = store
        return store

    def create(
        self, workspace: WorkspaceIdentity, topic_id: str, initial_request: str
    ) -> TopicStore:
        """为还没有库的 Workspace 建库，以这个话题为首条建立记录；失败时不登记，留下的目录下次按已有
        目录打开。"""
        store = TopicStore.initialize(
            self._root / workspace_directory_name(workspace),
            workspace,
            topic_id=topic_id,
            initial_request=initial_request,
            clock=self._clock,
        )
        self._opened[workspace] = store
        return store

    def list_workspaces(self) -> tuple[WorkspaceIdentity, ...]:
        """建过话题库的 Workspace，按目录名排列；任一目录核对不了归属时整次失败。"""
        if not self._root.is_dir():
            return ()
        opened = {workspace_directory_name(workspace): workspace for workspace in self._opened}
        workspaces = []
        for directory in sorted(self._root.iterdir()):
            if not _is_library_directory(directory):
                continue
            workspace = opened.get(directory.name)
            if workspace is None:
                workspace = _verified_workspace(directory)
            workspaces.append(workspace)
        return tuple(workspaces)

    def close(self) -> None:
        """逐库关闭索引与原始文件并释放目录锁；某个库关闭失败时记下，继续关闭其余的库。"""
        opened, self._opened = self._opened, {}
        for workspace, store in opened.items():
            try:
                store.close()
            except Exception:
                logger.warning(
                    "关闭话题库失败，继续关闭其余的库: reason=topic_store_close_failed, "
                    "workspace_id=%s",
                    workspace.workspace_id,
                    exc_info=True,
                )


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


def _is_library_directory(path: Path) -> bool:
    """根目录下的话题库目录：名字形如归属摘要，或者其中有原始记录，被改过名的库也不漏掉。"""
    return path.is_dir() and (
        _DIRECTORY_NAME.fullmatch(path.name) is not None or (path / RECORDS_FILE).is_file()
    )


def _verified_workspace(directory: Path) -> WorkspaceIdentity:
    """还没打开的库：从首条建立记录读出归属，并核对目录名正是它的摘要；目录名只用来定位。"""
    try:
        workspace = TopicStore.read_workspace(directory)
        if workspace_directory_name(workspace) != directory.name:
            raise WorkspaceMismatchError(
                details={"resource": "topic_store", "reason": "directory_name_mismatch"}
            )
    except (StorageReadError, WorkspaceMismatchError, ResourceUnavailableError) as error:
        logger.warning(
            "话题库目录核对不了归属，本次枚举失败: reason=topic_directory_unverified, "
            "directory=%s, error_class=%s",
            directory.name,
            type(error).__name__,
        )
        raise
    return workspace


__all__ = ["TopicStores", "workspace_directory_name"]
