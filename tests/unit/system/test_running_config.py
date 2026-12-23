"""运行配置与期望配置：立即生效的字段原地写入运行配置，其余字段等待重启。"""

import pytest

from hivememory.config.app import HiveMemoryConfig
from hivememory.system.running_config import (
    IMMEDIATE_FIELDS,
    apply_immediate_fields,
    pending_restart,
)


@pytest.mark.parametrize("path", IMMEDIATE_FIELDS)
def test_every_immediate_field_exists_in_the_config_model(path):
    """清单中的路径与配置模型一致；改名后留下的旧路径永远不会被应用。"""
    node = HiveMemoryConfig()
    *parents, leaf = path.split(".")
    for name in parents:
        node = getattr(node, name)

    assert leaf in type(node).model_fields


def test_immediate_field_reaches_the_component_holding_the_running_segment():
    """立即生效的字段写入组件装配时取得的同一个配置段对象，组件下一次读取即得到新值；
    其余字段不改写运行配置，列为等待重启。"""
    running = HiveMemoryConfig()
    held_segment = running.patchouli.retrieval
    desired = running.model_copy(deep=True)
    desired.patchouli.retrieval.retriever.top_k = 8
    desired.logging.level = "DEBUG"

    applied = apply_immediate_fields(running, desired)

    assert applied == ["patchouli.retrieval.retriever.top_k"]
    assert held_segment.retriever.top_k == 8
    assert running.logging.level == "INFO"
    assert pending_restart(running, desired) == ["logging.level"]


def test_switched_strategy_waits_for_restart_as_a_whole():
    """切换了类型的策略整段等待重启，同时变化的立即生效字段不写到旧类型的对象上。"""
    running = HiveMemoryConfig()
    desired = HiveMemoryConfig(
        memory_compiler={
            "retrieval_context": {"strategy": {"type": "cascade", "max_memory_tokens": 999}}
        }
    )

    assert apply_immediate_fields(running, desired) == []
    assert running.memory_compiler.retrieval_context.strategy.type == "compact"
    assert running.memory_compiler.retrieval_context.strategy.max_memory_tokens == 2000
    assert pending_restart(running, desired) == ["memory_compiler.retrieval_context.strategy"]
