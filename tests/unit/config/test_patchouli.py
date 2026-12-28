"""Patchouli 配置：书库中各个库的位置不能相互占用。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from hivememory.config.patchouli import MemoryLibraryConfig

DATABASES = pytest.mark.parametrize(
    ("library", "name"),
    [("short_term", "短期进展库"), ("mid_term", "中期记录库")],
    ids=["short-term", "mid-term"],
)


@DATABASES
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
def test_a_database_cannot_sit_in_the_topic_directory(library, name, db_path):
    """话题库会移除自己用不了的索引并从原文重建，正式库放进它的目录就可能被当作索引删掉。"""
    with pytest.raises(ValidationError, match=name):
        MemoryLibraryConfig.model_validate(
            {"topics": {"root_dir": "data/topics"}, library: {"db_path": db_path}}
        )


@DATABASES
def test_a_database_beside_the_topic_directory_is_accepted(library, name):
    """名字以话题目录开头的同级路径不在目录里，按路径比较而不是按字符串前缀。"""
    MemoryLibraryConfig.model_validate(
        {"topics": {"root_dir": "data/topics"}, library: {"db_path": "data/topics.db"}}
    )


@pytest.mark.parametrize(
    ("short", "mid"),
    [
        ("data/memory.db", "./data/../data/memory.db"),
        ("data/memory.db", "data/memory.db-journal"),
        ("data/memory.db-wal", "data/memory.db"),
        ("data/memory.db", "./data/../data/memory.db-shm"),
    ],
    ids=["same-file", "journal", "wal-of-mid-term", "shm"],
)
def test_the_two_databases_cannot_share_a_file(short, mid):
    """只开其中一个库时，SQLite 也可能清理它的伴随文件。"""
    with pytest.raises(ValidationError, match="同一个文件"):
        MemoryLibraryConfig.model_validate(
            {"short_term": {"db_path": short}, "mid_term": {"db_path": mid}}
        )
