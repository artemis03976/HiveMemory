"""QdrantVectorIndex 的签名：决定一条记忆的点要重算向量、只改投影还是不动。"""

from __future__ import annotations

import pytest

from hivememory.core.models import (
    IndexLayer,
    MemoryAccessPolicy,
    MemoryAtom,
    MemoryType,
    MemoryVisibility,
    PayloadLayer,
)
from hivememory.memory_library import QdrantVectorIndex
from tests.helpers.memory import make_memory_metadata


def _memory() -> MemoryAtom:
    return MemoryAtom(
        meta=make_memory_metadata(source_agent_id="writer", user_id="u1"),
        index=IndexLayer(
            title="日期解析",
            summary="解析 ISO 日期字符串的做法",
            tags=["python", "date"],
            memory_type=MemoryType.FACT,
        ),
        payload=PayloadLayer(content="def parse_date(s): ..."),
    )


# 签名只用原子计算，不访问 Qdrant。
INDEX = QdrantVectorIndex(store=None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("change", "vectors_change", "projection_changes"),
    [
        ("content", False, False),
        ("summary", True, False),
        ("tag_order", True, False),
        ("access_policy", False, True),
        ("access_count", False, False),
    ],
)
def test_signature_follows_compiled_text_and_projection(change, vectors_change, projection_changes):
    """正文与访问计数不进索引；摘要或标签顺序改变向量文本；读取策略只改投影。"""
    before = _memory()
    after = before.model_copy(deep=True)
    if change == "content":
        after.payload.content = "def parse_date(s):\n    return None"
    elif change == "summary":
        after.index.summary = "改写后的摘要"
    elif change == "tag_order":
        after.index.tags = list(reversed(after.index.tags))
    elif change == "access_policy":
        after.meta.access_policy = MemoryAccessPolicy(
            visibility=MemoryVisibility.PRIVATE, target_agent_id="writer"
        )
    else:
        after.meta.lifecycle.access_count += 1

    old, new = INDEX.signature(before), INDEX.signature(after)

    assert (old.vector_input_hash != new.vector_input_hash) is vectors_change
    assert (old.projection_hash != new.projection_hash) is projection_changes
