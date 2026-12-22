"""话题时间线回查工具的集成测试：从命令入口在隔离目录中建立话题、回放交互并按原范围读回。

被测对象：``hivememory_lab.replay.topics`` 的命令与真实的 ``TopicStore``，运行时回放另经线上的话题使魔与
话题运行时；每条命令各自打开、关闭目录，无论成功还是失败都不留下话题线程。
保护的契约：
- 空话题跨次打开仍在，初始摘要保留请求；空事件序列的一轮在该行被拒绝，话题仍为空；
- 回放逐轮输出实际话题、位置与接收时间；命名结果晚于后续交互到达，重复建立仍读到它；
- 重交指定另一个话题仍返回首次的归属与接收时间；只补上结束时间的重交报告冲突，读回仍为未知；
- 来源时间更早的补交排在末尾；固定范围重读得到同样的完整记录；
- 回放在出错的一行停止，报告行号与标识，不输出正文与附件令牌；修正后整批重交，已确认的轮次不变；
- 运行时回放中，同样的交互因首次确认归属的时机不同而得到不同的话题池：轮内已确认的一轮在话题换出后
  交回原话题而不换回它，轮末才首次确认的一轮在写回时把话题换入；重交沿用首次的位置与接收时间；
- 运行时回放在出错的一行停止，此前的结果仍可回读，诊断不含正文与初始请求，输入不能指定池顺序；
- 运行时回放只使用给定目录中已经建好、归属相符的话题库：不建库、不在目录下另分子目录，失败之后目录可以
  立即重新打开；
- 一轮写成之后回查失败时，这一行不输出成功，写入保留，从头重交得到首次的位置与接收时间。
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest

from hivememory.core.errors import StorageReadError
from hivememory.core.models import Interaction, TurnEvent, WorkspaceAssetRef
from hivememory.memory_library.topics import TopicStore
from hivememory_lab.replay.topics import main
from tests.helpers.sessions import make_interaction

_REQUEST = "帮我比较两套部署方案"


def _command(directory: Path, *args: str) -> list[str]:
    return ["--dir", str(directory), "--owner", "u1", "--workspace", "w1", *args]


def _assert_no_topic_thread() -> None:
    assert not [t for t in threading.enumerate() if t.name.startswith("patchouli-topics")]


def _run(capsys: pytest.CaptureFixture[str], directory: Path, *args: str) -> list[dict[str, Any]]:
    main(_command(directory, *args))
    _assert_no_topic_thread()
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


def _fail(capsys: pytest.CaptureFixture[str], directory: Path, *args: str) -> tuple[list, str]:
    """命令以非零状态退出，返回退出前输出的行与 stderr。"""
    with pytest.raises(SystemExit) as exit_info:
        main(_command(directory, *args))
    assert exit_info.value.code == 1
    _assert_no_topic_thread()
    captured = capsys.readouterr()
    return [json.loads(line) for line in captured.out.splitlines()], captured.err


def _input(path: Path, rows: list[tuple[str, Interaction | dict[str, Any]]]) -> Path:
    lines = []
    for topic_id, interaction in rows:
        body = interaction if isinstance(interaction, dict) else interaction.model_dump(mode="json")
        lines.append(json.dumps({"topic_id": topic_id, "interaction": body}, ensure_ascii=False))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _turn(interaction_id: str, session_id: str, **fields: Any) -> Interaction:
    events = [
        TurnEvent(kind="user_message", sequence=0, content=f"{interaction_id}：方案的取舍"),
        TurnEvent(
            kind="tool_call",
            sequence=1,
            content="",
            action_id="a1",
            tool_name="Read",
            status="success",
            result="方案甲更省",
        ),
        TurnEvent(kind="assistant_message", sequence=2, content="选甲"),
    ]
    return make_interaction(
        interaction_id,
        session_id=session_id,
        turn_events=events,
        used_attachments=(WorkspaceAssetRef(token=f"tok-{interaction_id}", asset_id="plan"),),
        **fields,
    )


def test_cross_session_timeline_is_read_back_with_the_same_range(tmp_path, capsys):
    directory = tmp_path / "timeline"
    i3 = _turn("I3", "乙", started_at=1000.0)
    _run(capsys, directory, "create", "X", "--init", "--request", _REQUEST)
    _run(capsys, directory, "create", "Y")

    topics = _run(capsys, directory, "list")
    assert [(t["topic_id"], t["topic_title"], t["interaction_count"]) for t in topics] == [
        ("X", "新建话题", 0),
        ("Y", "新建话题", 0),
    ]
    assert topics[0]["topic_summary"] == _REQUEST

    empty_i1 = {**_turn("I1", "甲").model_dump(mode="json"), "turn_events": []}
    _, error = _fail(
        capsys, directory, "replay", str(_input(tmp_path / "a.jsonl", [("X", empty_i1)]))
    )
    assert error.startswith("line 1 topic_id=X interaction_id=I1:")
    assert _run(capsys, directory, "read", "X") == []

    placed = _run(
        capsys,
        directory,
        "replay",
        str(
            _input(
                tmp_path / "b.jsonl",
                [
                    ("X", _turn("I1", "甲")),
                    ("Y", _turn("I2", "甲")),
                    ("X", i3),
                    ("X", _turn("I4", "甲")),
                ],
            )
        ),
    )
    assert [(p["line"], p["interaction_id"], p["topic_id"], p["position"]) for p in placed] == [
        (1, "I1", "X", 1),
        (2, "I2", "Y", 1),
        (3, "I3", "X", 2),
        (4, "I4", "X", 3),
    ]
    remembered = _run(capsys, directory, "read", "X", "--first", "2", "--last", "3")

    _run(
        capsys,
        directory,
        *("update", "X", "--seen-title", "新建话题", "--seen-summary", _REQUEST),
        *("--title", "部署方案比较", "--summary", "比较两套部署方案的取舍"),
    )
    [x] = _run(capsys, directory, "create", "X", "--request", _REQUEST)
    assert (x["topic_title"], x["topic_summary"]) == ("部署方案比较", "比较两套部署方案的取舍")
    assert _run(capsys, directory, "show", "X")[0]["interaction_count"] == 3
    [first] = _run(capsys, directory, "read", "X", "--first", "1", "--last", "1")
    assert Interaction.model_validate(first["interaction"]) == _turn("I1", "甲")

    [again] = _run(capsys, directory, "replay", str(_input(tmp_path / "c.jsonl", [("Y", i3)])))
    assert (again["topic_id"], again["position"], again["received_at"]) == (
        "X",
        2,
        placed[2]["received_at"],
    )
    completed = i3.model_copy(update={"completed_at": 2000.0})
    _, error = _fail(
        capsys, directory, "replay", str(_input(tmp_path / "d.jsonl", [("X", completed)]))
    )
    assert "workspace.topic.conflict" in error
    assert (
        _run(capsys, directory, "read", "X", "--first", "2", "--last", "2")[0]["interaction"][
            "completed_at"
        ]
        is None
    )
    assert [t["interaction_count"] for t in _run(capsys, directory, "list")] == [3, 1]

    [i5] = _run(
        capsys,
        directory,
        "replay",
        str(_input(tmp_path / "e.jsonl", [("X", _turn("I5", "丙", started_at=900.0))])),
    )
    assert i5["position"] == 4
    [stored_i5] = _run(capsys, directory, "read", "X", "--first", "4")
    assert stored_i5["interaction"]["started_at"] == 900.0
    assert stored_i5["received_at"] == i5["received_at"] != 900.0

    reread = _run(capsys, directory, "read", "X", "--first", "2", "--last", "3")
    assert reread == remembered
    assert [Interaction.model_validate(r["interaction"]) for r in reread] == [i3, _turn("I4", "甲")]
    assert [r["interaction"]["session_id"] for r in reread] == ["乙", "甲"]
    assert _run(capsys, directory, "lookup", "I3") == [
        {
            "interaction_id": "I3",
            "topic_id": "X",
            "position": 2,
            "received_at": placed[2]["received_at"],
        }
    ]
    [report] = _run(capsys, directory, "rebuild")
    assert (report["topics"], report["interactions"]) == (2, 5)
    assert report["indexed_bytes"] == (directory / "records.jsonl").stat().st_size


def test_stopped_batch_is_resubmitted_whole_after_the_fix(tmp_path, capsys):
    directory = tmp_path / "timeline"
    _run(capsys, directory, "create", "X", "--init")
    i2 = _turn("I2", "甲").model_dump(mode="json")
    # 校验错误的原始说明会带上出错的输入：这里是事件正文与缺了资产标识的附件令牌。
    broken = json.loads(json.dumps(i2))
    broken["turn_events"][0] = {"content": "机密正文", "kind": "user_message", "sequence": 0}
    broken["turn_events"][0]["response_index"] = 1
    broken["used_attachments"] = [{"token": "tok-secret"}]
    batch = tmp_path / "batch.jsonl"
    _input(batch, [("X", _turn("I1", "甲")), ("X", broken), ("X", _turn("I3", "甲"))])

    confirmed, error = _fail(capsys, directory, "replay", str(batch))

    assert [row["interaction_id"] for row in confirmed] == ["I1"]
    assert error.startswith("line 2 topic_id=X interaction_id=I2:")
    assert "turn_events.0" in error and "used_attachments.0.asset_id" in error
    assert "机密正文" not in error and "tok-secret" not in error

    _input(batch, [("X", _turn("I1", "甲")), ("X", i2), ("X", _turn("I3", "甲"))])
    resubmitted = _run(capsys, directory, "replay", str(batch))
    assert [(row["interaction_id"], row["position"]) for row in resubmitted] == [
        ("I1", 1),
        ("I2", 2),
        ("I3", 3),
    ]
    assert resubmitted[0]["received_at"] == confirmed[0]["received_at"]


@pytest.mark.parametrize(
    "line",
    [
        {"topic_id": "X", "interaction": {}, "position": 1},
        {"topic_id": "X", "received_at": 1.0, "interaction": {}},
    ],
    ids=["position", "received-at"],
)
def test_replay_input_cannot_assign_position_or_receipt_time(tmp_path, capsys, line):
    directory = tmp_path / "timeline"
    _run(capsys, directory, "create", "X", "--init")
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps(line) + "\n", encoding="utf-8")

    _, error = _fail(capsys, directory, "replay", str(path))

    assert "exactly topic_id and interaction" in error
    assert _run(capsys, directory, "read", "X") == []


def _operations(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    return path


def _timeline_with_six_empty_topics(capsys: pytest.CaptureFixture[str], directory: Path) -> None:
    _run(capsys, directory, "create", "A", "--init")
    for topic_id in "BCDEF":
        _run(capsys, directory, "create", topic_id)


def test_runtime_shows_when_a_turn_is_first_determined(tmp_path, capsys):
    """同一轮在轮内确认与在轮末首次确认，原文与写回时刻相同，话题池不同。"""
    evaluation = make_interaction("I", "重跑两组评测", "两组均已通过", session_id="s1")
    receive = {"op": "receive", "target": "A", "interaction": evaluation.model_dump(mode="json")}
    others = [
        {"op": "determine", "interaction_id": f"I{topic_id}", "target": topic_id}
        for topic_id in "BCDEF"
    ]
    query = {"op": "query", "interaction_id": "I"}
    early_rows = [
        {"op": "determine", "interaction_id": "I", "target": "A"},
        *others,
        query,
        receive,
        query,
        receive,
        {"op": "determine", "interaction_id": "I2", "target": "A"},
    ]
    late_rows = [*others, query, receive, query, receive]
    outputs = {}
    for name, rows in [("early", early_rows), ("late", late_rows)]:
        directory = tmp_path / name
        _timeline_with_six_empty_topics(capsys, directory)
        outputs[name] = _run(
            capsys,
            directory,
            *("runtime", "--capacity", "5", str(_operations(tmp_path / f"{name}.jsonl", rows))),
        )
    early, late = outputs["early"], outputs["late"]
    others_pool = ["B", "C", "D", "E", "F"]

    assert early[5]["pool"] == late[4]["pool"] == others_pool
    assert (early[6]["topic_id"], early[6]["pool"]) == ("A", others_pool)
    assert (late[5]["topic_id"], late[5]["pool"]) == (None, others_pool)
    for written, pool in [(early[7], others_pool), (late[6], ["C", "D", "E", "F", "A"])]:
        assert (written["op"], written["topic_id"], written["position"]) == ("receive", "A", 1)
        assert written["pool"] == pool
    for first, query_after, redelivered in [early[7:10], late[6:9]]:
        assert query_after["topic_id"] == "A"
        assert (redelivered["position"], redelivered["received_at"]) == (1, first["received_at"])
        assert redelivered["pool"] == first["pool"]
    assert (early[10]["topic_id"], early[10]["pool"]) == ("A", ["C", "D", "E", "F", "A"])
    assert early[10]["line"] == len(early_rows)

    for name in ("early", "late"):
        directory = tmp_path / name
        [stored] = _run(capsys, directory, "read", "A")
        assert Interaction.model_validate(stored["interaction"]) == evaluation
        assert [t["interaction_count"] for t in _run(capsys, directory, "list")] == [
            1,
            0,
            0,
            0,
            0,
            0,
        ]


@pytest.mark.parametrize(
    ("bad", "reason"),
    [
        ({"op": ["determine"], "interaction_id": "I3", "target": "A"}, "op must be one of"),
        ({"op": "determine", "interaction_id": "I3", "target": "A", "pool": ["A"]}, "takes"),
        (
            {"op": "determine", "interaction_id": "I3", "target": "A", "initial_request": ["机密"]},
            "initial_request must be a string",
        ),
        (
            {
                "op": "determine",
                "interaction_id": "I3",
                "target": "Z",
                "initial_request": "机密请求",
            },
            "workspace.resource.not_found",
        ),
        (
            {
                "op": "receive",
                "target": "A",
                "interaction": {
                    **make_interaction("I3").model_dump(mode="json"),
                    "turn_events": [
                        {"kind": "user_message", "sequence": -1, "content": "机密正文"}
                    ],
                },
            },
            "strictly increasing",
        ),
    ],
    ids=["unknown-op", "pool-order", "non-string-field", "missing-target", "invalid-interaction"],
)
def test_runtime_stops_at_the_bad_operation(tmp_path, capsys, bad, reason):
    directory = tmp_path / "timeline"
    _timeline_with_six_empty_topics(capsys, directory)
    good = [
        {"op": "determine", "interaction_id": "I1", "target": "B"},
        {
            "op": "receive",
            "interaction": make_interaction("I2").model_dump(mode="json"),
            "target": "A",
        },
    ]
    path = _operations(tmp_path / "ops.jsonl", [*good, bad, good[0]])
    files = sorted(directory.iterdir())

    confirmed, error = _fail(capsys, directory, "runtime", "--capacity", "5", str(path))

    assert [row["line"] for row in confirmed] == [1, 2]
    assert error.startswith("line 3 ") and "interaction_id=I3" in error.splitlines()[0]
    assert reason in error
    assert "机密" not in error
    assert _run(capsys, directory, "lookup", "I2")[0]["topic_id"] == "A"
    assert sorted(directory.iterdir()) == files


def test_runtime_only_uses_the_library_already_built_for_the_workspace(tmp_path, capsys):
    """目录不存在时不隐式建库；归属不符时拒绝，随后仍可按原归属打开。"""
    path = _operations(
        tmp_path / "ops.jsonl",
        [{"op": "determine", "interaction_id": "I", "target": "NEW_TOPIC"}],
    )
    run = ("runtime", "--capacity", "5", str(path))
    missing, built = tmp_path / "missing", tmp_path / "timeline"
    _run(capsys, built, "create", "A", "--init")

    _, not_built = _fail(capsys, missing, *run)
    with pytest.raises(SystemExit):
        main(["--dir", str(built), "--owner", "u2", "--workspace", "w1", *run])
    mismatched = capsys.readouterr().err

    assert "records_missing" in not_built
    assert not missing.exists()
    assert "workspace.mismatch" in mismatched
    assert [topic["topic_id"] for topic in _run(capsys, built, "list")] == ["A"]


def test_runtime_does_not_report_a_receipt_it_cannot_look_up(tmp_path, capsys, monkeypatch):
    directory = tmp_path / "timeline"
    _run(capsys, directory, "create", "A", "--init")
    receive = {
        "op": "receive",
        "target": "A",
        "interaction": make_interaction("I", "机密正文").model_dump(mode="json"),
    }
    path = _operations(tmp_path / "ops.jsonl", [receive])

    def unreadable(_store, _workspace, _interaction_id):
        raise StorageReadError(details={"stage": "read"})

    with monkeypatch.context() as broken:
        broken.setattr(TopicStore, "lookup", unreadable)
        reported, error = _fail(capsys, directory, "runtime", "--capacity", "5", str(path))

    [written] = _run(capsys, directory, "lookup", "I")
    [resent] = _run(capsys, directory, "runtime", "--capacity", "5", str(path))
    assert reported == []
    assert error.startswith("line 1 op=receive interaction_id=I target=A: storage.read_failed")
    assert "机密" not in error
    assert (written["topic_id"], written["position"]) == ("A", 1)
    assert (resent["position"], resent["received_at"]) == (1, written["received_at"])
