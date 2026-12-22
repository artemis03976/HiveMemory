"""话题时间线的原始记录：每个 Workspace 一份只追加的 JSON Lines 文件。

文件是话题时间线唯一的事实来源。建立话题、追加交互与更新元信息各写一行，不同话题的记录交错出现；
每行是一个 UTF-8 JSON 对象，以一个 LF 结束，带 ``format_version`` 与 ``kind``，正文中的换行按 JSON
规则转义。读取方式变化时调整索引与解析，不改写已有的行。

本模块只负责编解码与文件读写；什么时候写、写成后怎样确认，由 ``TopicDirectory`` 协调。
"""

from __future__ import annotations

import json
import os
from collections.abc import Generator
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from hivememory.core.models import Topic, TopicInteraction

FORMAT_VERSION = 1


class TopicMetadataUpdate(BaseModel):
    """一次元信息更新：话题标识与成组写入的新标题、新摘要。"""

    topic_id: str = Field(min_length=1)
    topic_title: str
    topic_summary: str

    model_config = ConfigDict(frozen=True, extra="forbid")


TopicRecord = Topic | TopicInteraction | TopicMetadataUpdate

_RECORD_KINDS: dict[str, type[TopicRecord]] = {
    "created": Topic,
    "interaction": TopicInteraction,
    "metadata": TopicMetadataUpdate,
}
_KIND_OF = {model: kind for kind, model in _RECORD_KINDS.items()}


def encode_record(record: TopicRecord) -> bytes:
    """编码为完整的一行，以 LF 结束。"""
    body: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "kind": _KIND_OF[type(record)],
        **record.model_dump(mode="json"),
    }
    return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"


def decode_record(line: bytes) -> TopicRecord:
    """解码完整的一行（含结尾的 LF）。

    不是一条合法记录时抛出 ``ValueError``：缺少结尾的 LF、不是 UTF-8 JSON 对象、原文版本或记录
    种类不认识，以及字段不合模型。
    """
    if not line.endswith(b"\n"):
        raise ValueError("record line must end with LF")
    body = json.loads(line)
    if not isinstance(body, dict):
        raise ValueError("record must be a JSON object")
    version = body.pop("format_version", None)
    if version != FORMAT_VERSION:
        raise ValueError(f"unknown record format_version: {version!r}")
    model = _RECORD_KINDS.get(body.pop("kind", None))
    if model is None:
        raise ValueError("unknown record kind")
    return model.model_validate(body)


class RecordFile:
    """原始记录文件的读写：追加完整的一行、同步落盘、按字节读取与按文件顺序逐行读取。

    追加与读取共用一个不经 Python 缓冲的句柄；逐行读取另开一个只读句柄，一次只持有一行。
    """

    def __init__(self, path: Path, *, create: bool = False) -> None:
        self._path = path
        # 新建时要求文件尚不存在，避免把已有的记录当作新库的开头。
        self._file = open(path, "x+b" if create else "r+b", buffering=0)

    @property
    def size(self) -> int:
        return os.fstat(self._file.fileno()).st_size

    def append(self, line: bytes) -> None:
        """在文件末尾写下完整的一行，不同步落盘。

        写到一半失败时文件末尾留下没有 LF 的残行，由恢复清除。
        """
        self._file.seek(0, os.SEEK_END)
        written = 0
        while written < len(line):
            written += self._file.write(line[written:])

    def sync(self) -> None:
        """把已写下的内容同步落盘；保障以操作系统与存储设备实际提供的能力为限。"""
        os.fsync(self._file.fileno())

    def read_at(self, offset: int, length: int) -> bytes:
        """从 ``offset`` 起读取至多 ``length`` 字节；到文件末尾时返回的字节更少。"""
        self._file.seek(offset)
        chunks: list[bytes] = []
        remaining = length
        while remaining > 0:
            chunk = self._file.read(remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def read_line(self, offset: int) -> bytes:
        """从 ``offset`` 起读取一行；文件末尾没有 LF 的残行原样返回，到文件末尾时返回空串。"""
        with open(self._path, "rb") as reader:
            reader.seek(offset)
            return reader.readline()

    def iter_lines(self, start: int) -> Generator[tuple[int, bytes], None, None]:
        """从 ``start`` 起按文件顺序逐行给出 ``(起始偏移, 含 LF 的一行)``。

        文件末尾没有 LF 的残行也会给出，由调用方按是否以 LF 结束区分。
        """
        offset = start
        with open(self._path, "rb") as reader:
            reader.seek(start)
            for line in reader:
                yield offset, line
                offset += len(line)

    def truncate(self, size: int) -> None:
        """把文件截到 ``size`` 字节并同步落盘；只用于清除文件末尾的残行。"""
        self._file.truncate(size)
        self.sync()

    def close(self) -> None:
        self._file.close()


__all__ = [
    "FORMAT_VERSION",
    "RecordFile",
    "TopicMetadataUpdate",
    "TopicRecord",
    "decode_record",
    "encode_record",
]
