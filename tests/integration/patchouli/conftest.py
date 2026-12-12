"""Patchouli 集成测试共享的 fixture。"""

import pytest_asyncio

from tests.helpers.topics import TopicServices, build_topic_harness


@pytest_asyncio.fixture
async def topic_harness(tmp_path):
    """按组合根的方式装配话题的三部分，日志写在 ``tmp_path / "topics"``，参数见
    :func:`tests.helpers.topics.build_topic_harness`；测试结束时关闭话题的维护，写入或扫描开始的
    维护不留到下一个测试。"""
    built: list[TopicServices] = []

    def build(**options):
        harness = build_topic_harness(tmp_path, **options)
        built.append(harness[0])
        return harness

    yield build
    for topics in built:
        await topics.maintenance.close()
