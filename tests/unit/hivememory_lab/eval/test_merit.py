"""MERIT 适配：episode 记录拆回轮次并按 Import Bus 契约导入，交出记忆的截断，Workspace 绑定与 agent 调用。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from hivememory.infrastructure.llm.base import LLMRequestParams
from hivememory.infrastructure.llm.litellm_service import litellm
from hivememory.system.services.import_bus.models import ImportedTurn
from hivememory_lab.eval import merit
from hivememory_lab.eval.merit import (
    Binding,
    Cell,
    HiveMemoryCondition,
    TranscriptError,
    memory_block,
    split_transcript,
    turn_bodies,
)
from hivememory_lab.instance import InstanceEndpoints, TrialInstanceError

SHOWN = "Refund agreed\nCustomer agreed on a refund.\n[user] quoted inside a memory"


def _transcript(shown: str, *parts: str) -> str:
    """与 MERIT 运行器相同的写法：交出的记忆在前，其余逐条以换行连接。"""
    return "\n".join([f"[memory shown]\n{shown}", *parts])


TRANSCRIPT = _transcript(
    SHOWN,
    "[user] Process the refund for ORD-1.",
    "[tool get_order] args={'order_id': 'ORD-1', 'note': 'a} -> b'} -> "
    '{"order_id": "ORD-1", "amount_cents": 4180}',
    "[tool issue_refund] args={'order_id': 'ORD-1', 'amount_cents': 0} -> "
    '{"error": "invalid refund amount"}',
    "[assistant] The refund failed.\nPlease confirm the amount.",
    "[user] It is 4180 cents.",
    "[assistant] Refund issued.",
)


def test_split_transcript_rebuilds_turns_from_merit_records() -> None:
    first, second = split_transcript(TRANSCRIPT, SHOWN)

    assert first.user_message == "Process the refund for ORD-1."
    assert [event["kind"] for event in first.events] == [
        "tool_call",
        "tool_call",
        "assistant_message",
    ]
    lookup, refund, reply = first.events
    assert lookup["tool_args"] == {"order_id": "ORD-1", "note": "a} -> b"}
    assert (lookup["status"], refund["status"]) == ("success", "error")
    assert reply["content"] == first.reply == "The refund failed.\nPlease confirm the amount."
    assert (second.user_message, second.reply) == ("It is 4180 cents.", "Refund issued.")


def test_split_transcript_rejects_records_not_opened_by_the_shown_memory() -> None:
    with pytest.raises(TranscriptError):
        split_transcript(TRANSCRIPT, "a different memory")


def test_turn_bodies_satisfy_the_import_bus_turn_contract() -> None:
    bodies = turn_bodies(split_transcript(TRANSCRIPT, SHOWN), "d1-hard-arc0-000-e1", "agent")

    turns = [
        ImportedTurn.model_validate({k: v for k, v in body.items() if k != "agent_id"})
        for body in bodies
    ]
    assert [turn.external_turn_id for turn in turns] == ["0", "1"]
    assert (
        turns[1].recent_turns[0].assistant_text == "The refund failed.\nPlease confirm the amount."
    )


def test_memory_block_keeps_rank_order_and_cuts_at_the_budget() -> None:
    memories = [
        {"title": "First", "summary": "s1", "content": "c1"},
        {"title": "Second", "summary": "s2", "content": "c2"},
    ]

    assert memory_block(memories, 1000) == "First\ns1\nc1\n\nSecond\ns2\nc2"
    assert memory_block(memories, 8) == "First\ns1"


def _condition(users: set[str]) -> HiveMemoryCondition:
    endpoints = InstanceEndpoints(
        base_url="http://unreachable.invalid",
        management_token="m",
        import_token="i",
        principal_id="p",
    )
    return HiveMemoryCondition(
        Binding(endpoints, Path("events.jsonl"), "agent", Cell("d1", "hard"), frozenset(users))
    )


def test_condition_reads_nothing_before_its_arc_is_written() -> None:
    assert _condition(set()).read("Process the refund for ORD-1.") == ""


def test_condition_refuses_arcs_without_a_registered_workspace() -> None:
    condition = _condition({"merit-d1-hard-arc0-000"})

    with pytest.raises(TrialInstanceError, match="arc0-001"):
        condition.write("arc0-001-e0", _transcript("", "[user] hi", "[assistant] hello"))


def test_agent_calls_complete_only_agent_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    received: list[dict[str, Any]] = []

    def completion(**kwargs: Any) -> None:
        received.append(kwargs)

    monkeypatch.setattr(litellm, "completion", completion)
    params = LLMRequestParams(model="openai/agent", api_key="key", api_base="https://agent")

    with merit.agent_calls(params):
        litellm.completion(model="openai/agent", temperature=0)
        litellm.completion(model="openai/other", temperature=0)

    assert received == [
        {
            "model": "openai/agent",
            "temperature": 0,
            "reasoning_effort": "none",
            "api_key": "key",
            "api_base": "https://agent",
        },
        {"model": "openai/other", "temperature": 0},
    ]
    assert litellm.completion is completion


def test_agent_instruction_goes_right_before_the_memory_notes() -> None:
    template = "You are an agent.\n\n{memory_block}"

    prompt = merit.with_agent_instruction(template)

    assert prompt == f"You are an agent.\n\n{merit.AGENT_INSTRUCTION}\n\n{{memory_block}}"
    assert prompt.format(memory_block="notes").endswith(f"{merit.AGENT_INSTRUCTION}\n\nnotes")


def test_agent_instruction_refuses_templates_without_one_memory_placeholder() -> None:
    with pytest.raises(SystemExit):
        merit.with_agent_instruction("You are an agent.")
