"""Patchouli 配置：书库中各个库的位置不能相互占用。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from hivememory.config.patchouli import MemoryLibraryConfig


@pytest.mark.parametrize(
    "db_path",
    [
        "data/topics/index.db",
        "data/topics/short/progress.db",
        "data/topics",
        "./data/../data/topics/p.db",
    ],
    ids=["topic-index", "inside-topic-directory", "the-directory-itself", "unnormalised"],
)
def test_short_term_database_cannot_sit_in_the_topic_directory(db_path):
    """话题库会移除自己用不了的索引并从原文重建，进展库放进它的目录就可能被当作索引删掉。"""
    with pytest.raises(ValidationError, match="短期进展库"):
        MemoryLibraryConfig.model_validate(
            {"topics": {"root_dir": "data/topics"}, "short_term": {"db_path": db_path}}
        )


def test_short_term_database_beside_the_topic_directory_is_accepted():
    """名字以话题目录开头的同级路径不在目录里，按路径比较而不是按字符串前缀。"""
    MemoryLibraryConfig.model_validate(
        {"topics": {"root_dir": "data/topics"}, "short_term": {"db_path": "data/topics.db"}}
    )
