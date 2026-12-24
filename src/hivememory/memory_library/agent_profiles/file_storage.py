"""FileAgentProfileStorage：每份图纸保存成 ``<root_dir>`` 下的一个 Markdown 文件。

文件名是 agent_id，正文是人设，其余字段在 frontmatter 中，保存时间取文件的修改时间。手改文件与
经接口保存等同，下一次读取就生效。

核对与写入都在一次同步调用内完成，同一事件循环中的另一次操作无法插入。其他进程或编辑器在两者
之间写入同名文件时，可能被覆盖。
"""

from __future__ import annotations

import errno
import os
import re
from datetime import UTC, datetime
from pathlib import Path

import yaml

from hivememory.config.files import write_atomically
from hivememory.core.errors import InvalidAgentProfileError, StorageReadError, StorageWriteError
from hivememory.core.models import AgentProfile, StoredAgentProfile
from hivememory.memory_library.agent_profiles.store import (
    AGENT_ID_PATTERN,
    AgentProfileStoragePort,
    profile_from_fields,
)

_FRONTMATTER = re.compile(r"\A---\n(.*?)^---[ \t]*(?:\n|\Z)", re.DOTALL | re.MULTILINE)


class FileAgentProfileStorage(AgentProfileStoragePort):
    """按次打开并释放文件，不持有常驻资源；目录在首次写入时建立。"""

    def __init__(self, root_dir: str | Path) -> None:
        self._root = Path(root_dir)

    def list_ids(self) -> tuple[str, ...]:
        """枚举目录中的图纸文件；目录还不存在时为空，不能做标识的文件名不对应任何图纸。

        Windows 上文件名不区分大小写，按标识读取时会打开手工放入的大写文件名；这里同样把它
        列为小写的标识，列举与读取看到的是同一批图纸。
        """
        try:
            names = os.listdir(self._root)
        except FileNotFoundError:
            return ()
        except OSError as exc:
            raise StorageReadError(details={"resource": "agent_profile"}) from exc
        paths = [Path(os.path.normcase(name)) for name in names]
        return tuple(
            path.stem
            for path in paths
            if path.suffix == ".md" and AGENT_ID_PATTERN.fullmatch(path.stem)
        )

    def read(self, agent_id: str) -> StoredAgentProfile | None:
        """读取一份图纸；不能做标识的名字没有对应的文件，也不会被拼进路径。"""
        if AGENT_ID_PATTERN.fullmatch(agent_id) is None:
            return None
        path = self._path(agent_id)
        try:
            self._reject_non_directory()
            data = path.read_bytes()
            saved_at = _modified_at(path)
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise StorageReadError(
                details={"resource": "agent_profile", "agent_id": agent_id}
            ) from exc
        return StoredAgentProfile(profile=_decode(agent_id, data), saved_at=saved_at)

    def insert(self, profile: AgentProfile) -> StoredAgentProfile | None:
        """写入新文件；同名文件已经存在时不写，不论它能否解析。"""
        return self._save(profile, replacing=False)

    def replace(self, profile: AgentProfile) -> StoredAgentProfile | None:
        """整份替换已有的文件；文件已不存在时不写。替换失败时原文件不变。"""
        return self._save(profile, replacing=True)

    def delete(self, agent_id: str) -> bool:
        """删除文件，不读取内容；不能做标识的名字没有对应的文件，也不会被拼进路径。"""
        if AGENT_ID_PATTERN.fullmatch(agent_id) is None:
            return False
        try:
            self._reject_non_directory()
            self._path(agent_id).unlink()
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise StorageWriteError(
                details={"resource": "agent_profile", "agent_id": agent_id}
            ) from exc
        return True

    def _save(self, profile: AgentProfile, *, replacing: bool) -> StoredAgentProfile | None:
        """核对文件是否存在再写入；与 ``replacing`` 要求的前提不符时不写，返回 ``None``。

        先按读取的规则解析要写入的内容：标识不合格的图纸不会进入路径，写成的文件一定能读回。
        """
        agent_id = profile.agent_id or ""
        data = _encode(profile)
        saved = _decode(agent_id, data)
        path = self._path(agent_id)
        try:
            self._reject_non_directory()
            if path.exists() != replacing:
                return None
            write_atomically(path, data)
            saved_at = _modified_at(path)
        except OSError as exc:
            raise StorageWriteError(
                details={"resource": "agent_profile", "agent_id": agent_id}
            ) from exc
        return StoredAgentProfile(profile=saved, saved_at=saved_at)

    def _path(self, agent_id: str) -> Path:
        return self._root / f"{agent_id}.md"

    def _reject_non_directory(self) -> None:
        """目录可以还不存在；这个位置是普通文件时报错。

        Windows 访问普通文件之下的路径时只报告找不到，不核对就会当成没有图纸。
        """
        if self._root.exists() and not self._root.is_dir():
            raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), str(self._root))


def _modified_at(path: Path) -> datetime:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)


def _encode(profile: AgentProfile) -> bytes:
    """字段按模型中的顺序写出；没有覆盖的采样参数不写，读回时同样为空。"""
    fields = profile.model_dump(exclude={"agent_id", "persona"}, exclude_none=True)
    # 长文本不按宽度折行，便于直接编辑。
    frontmatter = yaml.safe_dump(fields, allow_unicode=True, sort_keys=False, width=2**31 - 1)
    body = f"\n{profile.persona}\n" if profile.persona else ""
    try:
        return f"---\n{frontmatter}---\n{body}".encode()
    except UnicodeEncodeError as exc:
        # 半个代理对等不能编码的字符：其他字段在校验时已经拒绝，只有人设会带到这里。
        raise InvalidAgentProfileError(
            details={"reason": "invalid_value", "agent_id": profile.agent_id, "field": "persona"}
        ) from exc


def _decode(agent_id: str, data: bytes) -> AgentProfile:
    try:
        # Windows 编辑器会写入 BOM 与 CRLF。
        text = data.decode("utf-8-sig").replace("\r\n", "\n")
    except UnicodeDecodeError as exc:
        raise InvalidAgentProfileError(
            details={"reason": "unreadable", "agent_id": agent_id}
        ) from exc
    match = _FRONTMATTER.match(text)
    if match is None:
        raise InvalidAgentProfileError(
            details={"reason": "missing_frontmatter", "agent_id": agent_id}
        )
    try:
        fields = yaml.safe_load(match.group(1))
    except (yaml.YAMLError, ValueError) as exc:
        # 写成日期形状却不存在的值（如 2001-99-99）抛出的是 ValueError。
        raise InvalidAgentProfileError(
            details={"reason": "invalid_frontmatter", "agent_id": agent_id}
        ) from exc
    if fields is None:
        fields = {}
    if not isinstance(fields, dict):
        raise InvalidAgentProfileError(
            details={"reason": "invalid_frontmatter", "agent_id": agent_id}
        )
    if "persona" in fields:
        # 人设是正文：frontmatter 里再写一份会被正文盖掉，按多余的字段拒绝。
        raise InvalidAgentProfileError(
            details={"reason": "unknown_field", "agent_id": agent_id, "fields": ["persona"]}
        )
    return profile_from_fields(agent_id, {**fields, "persona": text[match.end() :]})


__all__ = ["FileAgentProfileStorage"]
