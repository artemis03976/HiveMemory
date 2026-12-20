"""短期记忆离线回放的集成测试：从命令入口在导出的话题文件上划分进展范围、按顺序写出各段。

被测对象：``hivememory_lab.replay.short_term`` 的 ``plan`` 与 ``write`` 命令，划分用真实的感知引擎，
写作用真实的话题写作者；主配置与模型是替身。
保护的契约：
- 各轮按原文计量，工具结果整段计入，不按生成材料的展示上限截短；
- 样本结束不算停顿：没有止住的余段留在 ``pending``；``--force-tail`` 时余段止于末轮，原因是明确截止；
- 各段按顺序写，后一段拿到前面已经写成的各条；写失败时记下这一段并结束这个话题，后面的段不写；
- 是否补齐尾段记进运行记录，换了这个选项不能续写同一份输出；回放不写线上的话题库与短期库。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hivememory.config.app import HiveMemoryConfig
from hivememory.config.patchouli import LLMSummaryWriterConfig
from hivememory.core.models import ModelSelection
from hivememory_lab.common import read_jsonl
from hivememory_lab.replay import short_term
from tests.helpers.llm import DEFAULT_LLM_PARAMS, ScriptedLLMService

_AFTER_TOKENS = 1000


def _turn(number: int, created_at: float, *events: dict[str, Any]) -> dict[str, Any]:
    return {
        "block_id": f"b{number}",
        "turn_id": f"turn-{number}",
        "created_at": created_at,
        "outcome": "completed",
        "agent_id": "claude-code",
        "events": list(events),
    }


def _user(content: str) -> dict[str, Any]:
    return {"kind": "user_message", "sequence": 0, "content": content}


def _topics_file(tmp_path: Path) -> Path:
    """一个话题四轮，相邻两轮都只隔一分钟，积量依次为 500、811、1,200 与 10。

    第 2 轮带一份 3,200 个字符的工具结果：按原文计第 1～2 轮积到 1,311，越过阈值；若按生成材料中
    800 个字符的展示上限截短，只有 711，不会止住。
    """
    read = {
        "kind": "tool_call",
        "sequence": 1,
        "content": "",
        "action_id": "a1",
        "tool_name": "Read",
        "status": "success",
        "result": "r" * 3200,
    }
    row = {
        "topic_id": "t1",
        "topic_title": "评测",
        "topic_summary": "",
        "snapshots": 1,
        "skipped_turns": 0,
        "folds": [],
        "turns": [
            _turn(1, 0.0, _user("a" * 2000)),
            _turn(2, 60.0, _user("b" * 40), read),
            _turn(3, 120.0, _user("c" * 4800)),
            _turn(4, 180.0, _user("d" * 40)),
        ],
    }
    path = tmp_path / "topics.jsonl"
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def config(tmp_path, monkeypatch) -> HiveMemoryConfig:
    """主配置的替身：停顿阈值 1,800 秒、积量阈值 1,000，线上的话题库与短期库指向不存在的目录。"""
    config = HiveMemoryConfig()
    patchouli = config.patchouli
    patchouli.perception.progress_record_after_seconds = 1800
    patchouli.perception.progress_record_after_tokens = _AFTER_TOKENS
    patchouli.perception.topic_dir = str(tmp_path / "online" / "topics")
    patchouli.short_term.db_path = str(tmp_path / "online" / "short_term.db")
    patchouli.llm = ModelSelection(model_id="test-model")
    patchouli.perception.engine.summary_writer = LLMSummaryWriterConfig()
    monkeypatch.setattr(short_term, "load_app_config", lambda: config)
    return config


def _segments(row: dict[str, Any]) -> list[tuple[int, int, str, int]]:
    return [
        (e["first_turn"], e["last_turn"], e["reason"], e["covered_tokens"]) for e in row["entries"]
    ]


def test_plan_leaves_the_tail_pending_unless_it_is_forced(tmp_path, config):
    topics = _topics_file(tmp_path)

    short_term.main(["plan", str(topics), str(tmp_path / "natural.jsonl")])
    short_term.main(["plan", str(topics), str(tmp_path / "forced.jsonl"), "--force-tail"])
    [natural] = read_jsonl(tmp_path / "natural.jsonl")
    [forced] = read_jsonl(tmp_path / "forced.jsonl")

    assert (natural["turns"], natural["total_tokens"], natural["observed_at"]) == (4, 2521, 180.0)
    assert _segments(natural) == [
        (1, 2, "volume_threshold", 1311),
        (3, 3, "volume_threshold", 1200),
    ]
    assert natural["pending"] == {"first_turn": 4, "last_turn": 4}
    assert _segments(forced) == [*_segments(natural), (4, 4, "explicit", 10)]
    assert forced["pending"] is None


def test_write_stops_the_topic_at_a_failed_segment_and_keeps_its_runs_apart(
    tmp_path, config, monkeypatch
):
    """第二段的回复正文为空，写作失败：第三段不写。换掉 --force-tail 续跑同一份输出时拒绝运行。"""
    topics = _topics_file(tmp_path)
    out = tmp_path / "written.jsonl"
    llm = ScriptedLLMService('{"entry": "第一段"}', '{"entry": ""}')
    monkeypatch.setattr(short_term, "resolve_model", lambda selection: (llm, DEFAULT_LLM_PARAMS))
    command = ["write", str(topics), str(out), "--stop-tokens", "100000"]

    short_term.main([*command, "--force-tail"])
    [row] = read_jsonl(out)

    assert [(e["first_turn"], e["last_turn"], e["text"]) for e in row["entries"]] == [
        (1, 2, "第一段"),
        (3, 3, None),
    ]
    assert row["entries"][1]["error"] == "JSONParseError"
    assert "第一段" in llm.calls[1].messages[1]["content"]
    assert json.loads(out.with_suffix(".run.json").read_text(encoding="utf-8"))["force_tail"]
    with pytest.raises(SystemExit):
        short_term.main(command)
    assert read_jsonl(out) == [row]
    assert not (tmp_path / "online").exists()
