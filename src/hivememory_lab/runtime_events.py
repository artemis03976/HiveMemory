"""读运行时事件文件：后端把每个运行时事件按发出顺序逐行写进 ``runtime-events.jsonl``。"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

_ROTATED_SUFFIX = re.compile(r"\.(\d{4}-\d{2}-\d{2})$")


def read_runtime_events(paths: Iterable[Path]) -> Iterator[dict[str, Any]]:
    """按写入顺序逐个读出运行时事件文件中的事件。

    按天切分出的旧文件（``runtime-events.jsonl.YYYY-MM-DD``）按日期在前，没有日期后缀的当天文件在
    最后；同一个文件内按行的顺序。不按时间戳排序：总线按发出顺序逐行写入，而系统时钟可能回跳，
    时间戳不一定递增。
    """

    def write_order(path: Path) -> str:
        rotated = _ROTATED_SUFFIX.search(path.name)
        return rotated.group(1) if rotated else "9999-99-99"

    for path in sorted(paths, key=write_order):
        with path.open(encoding="utf-8") as lines:
            for line in lines:
                if line.strip():
                    yield json.loads(line)
