"""Claude Code 会话记录读取器的单元测试（合成会话记录，不读取真实对话）。

保护的契约：一轮从 ``turnOrigin`` 为 human 的消息，或在 agent 空闲时唤醒它的
后台通知、子 Agent 交回与宿主消息开始，唤醒没有用户消息（派生会话的交接说明
除外），子 Agent 交回的报告写为子 Agent 消息事件；助手文本、思考、工具
调用与工具结果映射为导入事件，助手事件带按消息标识编号的响应序号；本插件自身的
MCP 记忆工具归一化为 SEARCH、READ、
WRITE、UPDATE 能力调用，不带调用名与 hook 补上的轮次信息；插件清单、hooks 的
matcher 与连接器常量一致，principal、缺省 Agent、凭据变量与 hook 的解释器变量和插件服务
安装时登记、写入的一致；
子代理、元条目、压缩摘要、注入的内容、系统条目与不认识的条目跳过；中断标记
结束一轮；重复写入的块按消息与块位置去重；只读完整行；游标之前的条目不形成
轮次；会话标识取自记录内容，与文件名不同时报告。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from connector.claude_code.reader import (
    HARNESS,
    MCP_SERVER_NAME,
    PLUGIN_NAME,
    ClaudeCodeReader,
    plugin_tool_name,
)

from hivememory.system.plugins.harnesses import harness_by_id
from hivememory.system.plugins.service import PYTHON_ENV
from tests.unit.connectors.transcripts import (
    TranscriptWriter,
    text,
    thinking,
    tool_use,
)

reader = ClaudeCodeReader()


def test_turn_maps_thinking_tool_calls_results_and_final_text(tmp_path):
    """思考与外部工具调用按出现顺序成为事件，结果补全到调用上，状态为 error 或 success。

    一条 API 消息是一次响应：分成多个条目写入的同一消息共用响应序号，序号按消息首次
    写出事件的顺序从 1 起。
    """
    log = TranscriptWriter(tmp_path / "s.jsonl")
    log.prompt("p1", "测试挂了")
    log.assistant(thinking("先跑测试"), text("我先运行测试。"), message_id="m1")
    log.assistant(tool_use("toolu-1", "Bash", {"command": "pytest -q"}), message_id="m1")
    log.tool_result("toolu-1", "1 failed", is_error=True)
    log.assistant(tool_use("toolu-2", "Edit", {"file_path": "a.py"}), message_id="m2")
    log.tool_result("toolu-2", [{"type": "text", "text": "ok"}])
    log.assistant(text("已修复"), text("测试通过"), message_id="m3", model="claude-opus")

    [turn] = reader.read(str(log.path), 0)

    assert (turn.turn_id, turn.conversation_id, turn.user_message) == (
        "p1",
        "session-test",
        "测试挂了",
    )
    assert turn.events == [
        {"kind": "thought", "sequence": 1, "content": "先跑测试", "response_index": 1},
        {
            "kind": "assistant_message",
            "sequence": 2,
            "content": "我先运行测试。",
            "response_index": 1,
        },
        {
            "kind": "tool_call",
            "sequence": 3,
            "content": "",
            "response_index": 1,
            "action_id": "toolu-1",
            "tool_name": "Bash",
            "tool_args": {"command": "pytest -q"},
            "status": "error",
            "result": "1 failed",
        },
        {
            "kind": "tool_call",
            "sequence": 4,
            "content": "",
            "response_index": 2,
            "action_id": "toolu-2",
            "tool_name": "Edit",
            "tool_args": {"file_path": "a.py"},
            "status": "success",
            "result": "ok",
        },
        {"kind": "assistant_message", "sequence": 5, "content": "已修复", "response_index": 3},
        {"kind": "assistant_message", "sequence": 6, "content": "测试通过", "response_index": 3},
    ]
    assert turn.model_used == "claude-opus"


def test_unrecorded_results_leave_calls_without_outcome_and_stray_results_are_skipped(tmp_path):
    """并行调用只记下最后一个结果时，其余调用没有结局；找不到调用的结果不形成事件。"""
    log = TranscriptWriter(tmp_path / "s.jsonl")
    log.prompt("p1", "看两个文件")
    log.assistant(
        tool_use("toolu-1", "Read", {"file_path": "a"}),
        tool_use("toolu-2", "Read", {"file_path": "b"}),
        message_id="m1",
    )
    log.tool_result("toolu-2", "b 的内容")
    log.tool_result("toolu-x", "没有对应调用")

    [turn] = reader.read(str(log.path), 0)

    assert [
        (event["action_id"], event.get("status"), event.get("result")) for event in turn.events
    ] == [("toolu-1", None, None), ("toolu-2", "success", "b 的内容")]


def test_only_this_plugins_memory_tools_become_capability_calls(tmp_path):
    """本插件的记忆工具写动词与作用对象、不带调用名与轮次信息；其他 server 的同名工具、
    普通工具与作用对象形状不对的读取、更新写工具名，后者若写成 READ、UPDATE 会让服务端
    拒绝整轮。

    调用名固定为 Claude Code 文档给出的格式，拼名规则出错时这里失败。
    """
    log = TranscriptWriter(tmp_path / "s.jsonl")
    log.prompt("p1", "之前怎么部署的")
    calls = [
        (
            "toolu-1",
            "mcp__plugin_hivememory-connector_hivememory__memory_search",
            {"query": "部署"},
        ),
        (
            "toolu-2",
            "mcp__plugin_hivememory-connector_hivememory__memory_read",
            {"aliases": ["fact_a", "fact_b"]},
        ),
        ("toolu-3", "mcp__other__memory_search", {"query": "部署"}),
        ("toolu-4", "Bash", {"command": "ls"}),
        (
            "toolu-5",
            "mcp__plugin_hivememory-connector_hivememory__memory_read",
            {"aliases": "fact_a"},
        ),
        (
            "toolu-6",
            "mcp__plugin_hivememory-connector_hivememory__memory_write",
            {"content": "部署改为手动", "title": "部署", "turn": {"external_turn_id": "p1"}},
        ),
        (
            "toolu-7",
            "mcp__plugin_hivememory-connector_hivememory__memory_update",
            {"alias": "deploy_flow", "instruction": "改为手动", "turn": {"external_turn_id": "p1"}},
        ),
        (
            "toolu-8",
            "mcp__plugin_hivememory-connector_hivememory__memory_update",
            {"alias": ["deploy_flow"], "instruction": "改为手动", "turn": {}},
        ),
    ]
    for index, (tool_id, name, tool_input) in enumerate(calls):
        log.assistant(tool_use(tool_id, name, tool_input), message_id=f"m{index}")
        log.tool_result(tool_id, "结果")

    [turn] = reader.read(str(log.path), 0)

    assert [
        {
            key: value
            for key, value in event.items()
            if key not in ("sequence", "content", "response_index", "status", "result")
        }
        for event in turn.events
        if event["kind"] == "tool_call"
    ] == [
        {
            "kind": "tool_call",
            "action_id": "toolu-1",
            "verb": "SEARCH",
            "tool_args": {"query": "部署"},
        },
        {
            "kind": "tool_call",
            "action_id": "toolu-2",
            "verb": "READ",
            "targets": ["fact_a", "fact_b"],
        },
        {
            "kind": "tool_call",
            "action_id": "toolu-3",
            "tool_name": "mcp__other__memory_search",
            "tool_args": {"query": "部署"},
        },
        {
            "kind": "tool_call",
            "action_id": "toolu-4",
            "tool_name": "Bash",
            "tool_args": {"command": "ls"},
        },
        {
            "kind": "tool_call",
            "action_id": "toolu-5",
            "tool_name": "mcp__plugin_hivememory-connector_hivememory__memory_read",
            "tool_args": {"aliases": "fact_a"},
        },
        {
            "kind": "tool_call",
            "action_id": "toolu-6",
            "verb": "WRITE",
            "tool_args": {"content": "部署改为手动", "title": "部署"},
        },
        {
            "kind": "tool_call",
            "action_id": "toolu-7",
            "verb": "UPDATE",
            "targets": ["deploy_flow"],
            "tool_args": {"instruction": "改为手动"},
        },
        {
            "kind": "tool_call",
            "action_id": "toolu-8",
            "tool_name": "mcp__plugin_hivememory-connector_hivememory__memory_update",
            "tool_args": {"alias": ["deploy_flow"], "instruction": "改为手动"},
        },
    ]


def test_connector_constants_match_plugin_declarations():
    """标记依赖插件名与 server 名，导入依赖 principal，补轮次信息依赖 hooks 的 matcher，
    连接器按 hook 命令中的 harness 参数取配置，hook 优先使用插件服务写入的解释器：插件清单、
    .mcp.json、hooks.json 或插件服务的 harness 表改动时这里失败。"""
    plugin_root = Path(__file__).resolve().parents[3] / "integrations" / "hivememory"
    manifest = json.loads(
        (plugin_root / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8")
    )
    servers = json.loads((plugin_root / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"]
    hooks = json.loads((plugin_root / "hooks" / "hooks.json").read_text(encoding="utf-8"))["hooks"]

    assert manifest["name"] == PLUGIN_NAME
    assert list(servers) == [MCP_SERVER_NAME]
    assert servers[MCP_SERVER_NAME]["headers"]["X-Principal-ID"] == HARNESS.principal_id
    [pre_tool_use] = hooks["PreToolUse"]
    assert pre_tool_use["matcher"] == "|".join(
        plugin_tool_name(tool) for tool in ("memory_write", "memory_update", "memory_read")
    )
    commands = [
        handler["command"]
        for groups in hooks.values()
        for group in groups
        for handler in group["hooks"]
    ]
    assert all(f" {HARNESS.source} hook " in command for command in commands)
    assert all(command.startswith(f'"${{{PYTHON_ENV}:-') for command in commands)

    installed = harness_by_id("claude-code")
    assert installed.principal_id == HARNESS.principal_id
    assert installed.default_agent_id == HARNESS.default_agent_id
    assert installed.credential_env == HARNESS.token_env
    assert servers[MCP_SERVER_NAME]["headers"]["Authorization"] == (
        f"Bearer ${{{installed.credential_env}}}"
    )


def test_next_prompt_closes_the_previous_turn_at_its_line(tmp_path):
    """下一条由人发出的消息关闭上一轮，两轮的位置首尾相接；每一轮的开始时间取开启它的条目，
    不取其后的助手条目。"""
    log = TranscriptWriter(tmp_path / "s.jsonl")
    log.prompt("p1", "问题", timestamp="2026-10-21T08:00:00.000Z")
    log.assistant(text("回答"), message_id="m1", timestamp="2026-10-21T08:00:30.000Z")
    log.prompt("p2", "问题", timestamp="2026-10-21T09:00:00.000Z")
    log.assistant(text("回答"), message_id="m2", timestamp="2026-10-21T09:00:30.000Z")

    first, second = reader.read(str(log.path), 0)

    assert (first.closed_by_next_turn, second.closed_by_next_turn) == (True, False)
    assert first.start_offset == log.prompt_offsets["p1"]
    assert first.end_offset == second.start_offset == log.prompt_offsets["p2"]
    assert second.end_offset == log.path.stat().st_size
    assert (first.started_at, second.started_at) == (1792569600.0, 1792573200.0)


def test_non_conversation_entries_are_skipped(tmp_path):
    """子代理、元条目、压缩摘要、系统条目、不认识的条目与无正文的思考都不进入轮次；
    没有写出事件的助手条目也不占响应序号。"""
    log = TranscriptWriter(tmp_path / "s.jsonl")
    log.prompt("p1", "问题")
    log.prompt("side-prompt", "子代理任务", isSidechain=True)
    log.assistant(text("子代理的回复"), message_id="side", isSidechain=True)
    log.user_text("<command-name>/model</command-name>", isMeta=True)
    log.user_text("压缩摘要", isCompactSummary=True)
    log.raw(type="system", subtype="compact_boundary", uuid="sys", sessionId="session-test")
    log.raw(type="file-history-snapshot", messageId="x")
    log.raw(type="assistant", uuid="broken", message="not an object")
    log.assistant(thinking("   "), {"type": "redacted_thinking", "data": "x"}, text("回答"))

    [turn] = reader.read(str(log.path), 0)

    assert turn.events == [
        {"kind": "assistant_message", "sequence": 1, "content": "回答", "response_index": 1}
    ]


def test_interrupt_marker_ends_turn_without_opening_another(tmp_path):
    """Claude Code 写入的中断标记结束当前一轮，自身不是由人发出的消息。"""
    log = TranscriptWriter(tmp_path / "s.jsonl")
    log.prompt("p1", "写个脚本")
    log.assistant(text("好的，我先"), message_id="m1")
    log.user_text("[Request interrupted by user]")

    [turn] = reader.read(str(log.path), 0)

    assert turn.interrupted is True
    assert turn.closed_by_next_turn is False


def test_wakes_open_turns_but_injected_content_does_not(tmp_path):
    """后台通知、子 Agent 交回与宿主消息开启新轮，轮次标识取它的 uuid；注入的内容，以及会话中
    之后只有宿主附加块的 host_synthetic 条目不开启。"""
    log = TranscriptWriter(tmp_path / "s.jsonl")
    log.turn("p1")
    log.user_text("技能说明正文", sourceToolUseID="toolu-skill", turnCompanion=True)
    log.user_text(
        "<system-reminder>\nLinked sessions now: ai (idle).\n</system-reminder>",
        turnOrigin="host_synthetic",
        parentUuid="x",
    )
    log.prompt(
        "notice", "<task-notification>完成</task-notification>", turnOrigin="task_notification"
    )
    log.assistant(text("测试通过了"), message_id="m-notice")
    log.prompt(
        "handback",
        "Another Claude session sent a message: ...",
        turnOrigin="peer",
        isMeta=True,
        origin={"kind": "peer", "handbackReportText": "调研报告正文", "body": "包装后的正文"},
    )
    log.assistant(text("收到报告"), message_id="m-handback")
    log.prompt(
        "event", "<ci-monitor-event>检查失败</ci-monitor-event>", turnOrigin="sdk", parentUuid="x"
    )
    log.assistant(text("去修 CI"), message_id="m-event")

    first, notice, handback, event = reader.read(str(log.path), 0)

    assert [first.turn_id, notice.turn_id, handback.turn_id, event.turn_id] == [
        "p1",
        "notice",
        "handback",
        "event",
    ]
    assert first.closed_by_next_turn is True
    assert [notice.user_message, handback.user_message, event.user_message] == ["", "", ""]
    assert notice.events == [
        {"kind": "assistant_message", "sequence": 1, "content": "测试通过了", "response_index": 1}
    ]
    # 子 Agent 交回的消息不是模型响应，不带响应序号。
    assert handback.events[0] == {
        "kind": "subagent_message",
        "sequence": 1,
        "content": "调研报告正文",
    }
    assert event.events == [
        {"kind": "assistant_message", "sequence": 1, "content": "去修 CI", "response_index": 1}
    ]


@pytest.mark.parametrize("origin", ["sdk", "host_synthetic"])
def test_spawned_session_brief_is_the_first_user_message(tmp_path, origin):
    """由另一个会话开出的会话，开出它的会话写下的开始请求（没有 parentUuid）开启第一轮并作为
    用户消息，去掉 system-reminder：派生会话的交接说明为 sdk，桌面端开出的会话为 host_synthetic。"""
    log = TranscriptWriter(tmp_path / "s.jsonl")
    log.raw(type="queue-operation", operation="enqueue")
    log.prompt(
        "brief",
        "<system-reminder>\nLinked sessions now: ai (idle).\n</system-reminder>\n\n修好登录页的报错",
        turnOrigin=origin,
    )
    log.assistant(text("已修复"), message_id="m1")

    [turn] = reader.read(str(log.path), 0)

    assert (turn.turn_id, turn.user_message) == ("brief", "修好登录页的报错")


def test_host_blocks_are_removed_from_human_messages(tmp_path):
    """由人发出的消息去掉宿主附加的块，只留下用户说的话。"""
    log = TranscriptWriter(tmp_path / "s.jsonl")
    log.prompt(
        "p1",
        '<artifact-view-context artifact="a1">\n{"context":{}}\n</artifact-view-context>\n\n看看话题池',
    )
    log.assistant(text("好的"), message_id="m1")

    [turn] = reader.read(str(log.path), 0)

    assert turn.user_message == "看看话题池"


def test_messages_arriving_mid_run_join_the_running_turn(tmp_path):
    """agent 工作时插入的消息不带 turnOrigin：并入进行中的一轮，子 Agent 的报告写为事件。"""
    log = TranscriptWriter(tmp_path / "s.jsonl")
    log.prompt("p1", "并行调研三个仓库")
    log.assistant(tool_use("toolu-1", "Bash", {"command": "sleep 1"}), message_id="m1")
    log.user_text(
        "<task-notification>子任务完成</task-notification>",
        origin={"kind": "task-notification"},
    )
    log.user_text(
        "Another Claude session sent a message: ...",
        isMeta=True,
        origin={"kind": "peer", "body": "第一个仓库的结论"},
    )
    log.tool_result("toolu-1", "")
    log.assistant(text("汇总"), message_id="m2")

    [turn] = reader.read(str(log.path), 0)

    assert turn.turn_id == "p1"
    assert [(event["kind"], event["content"]) for event in turn.events] == [
        ("tool_call", ""),
        ("subagent_message", "第一个仓库的结论"),
        ("assistant_message", "汇总"),
    ]


def test_work_after_a_wake_beyond_the_cursor_forms_its_own_turn(tmp_path):
    """上一轮提交、游标越过它之后被唤醒的续作，从游标读取时自成一轮。"""
    log = TranscriptWriter(tmp_path / "s.jsonl")
    log.turn("p1")
    cursor = log.path.stat().st_size
    log.prompt(
        "notice", "<task-notification>完成</task-notification>", turnOrigin="task_notification"
    )
    log.assistant(text("继续处理结果"), message_id="m-notice")

    [turn] = reader.read(str(log.path), cursor)

    assert (turn.turn_id, turn.start_offset) == ("notice", cursor)
    assert reader.turn_id_at(str(log.path), cursor) == "notice"
    assert reader.last_turn_id(str(log.path), cursor) == "notice"


def test_prompt_without_session_id_falls_back_to_transcript_name(tmp_path):
    """条目缺少 ``sessionId`` 时，外部会话标识取会话记录的文件名。"""
    log = TranscriptWriter(tmp_path / "3f2a-session.jsonl")
    log.raw(
        type="user",
        uuid="p1",
        turnOrigin="human",
        message={"role": "user", "content": "问题"},
    )

    [turn] = reader.read(str(log.path), 0)

    assert turn.conversation_id == "3f2a-session"


def test_session_id_differing_from_file_name_is_reported(tmp_path):
    """会话标识取自记录内容；与文件名不同（例如复制自另一个会话的副本）时报告原因码。"""
    original = TranscriptWriter(tmp_path / "s-original.jsonl", session_id="s-original")
    original.turn("p1")
    copy = TranscriptWriter(tmp_path / "s-copy.jsonl", session_id="s-original")
    copy.turn("p1")

    assert [reader.conversation_id(str(log.path)) for log in (original, copy)] == [
        "s-original",
        "s-original",
    ]
    assert reader.unrecognized_structure(str(original.path)) == []
    assert reader.unrecognized_structure(str(copy.path)) == ["session_id_differs_from_file_name"]


def test_rewritten_blocks_are_deduplicated_by_message_and_block_position(tmp_path):
    """同一消息同一块位置重复写入只形成一次事件；正文相同但位置不同的块各自保留。"""
    log = TranscriptWriter(tmp_path / "s.jsonl")
    log.prompt("p1", "问题")
    log.assistant(text("好的"), text("好的"), tool_use("toolu-1", "Read", {"file_path": "a"}))
    duplicated = json.loads(log.path.read_text(encoding="utf-8").splitlines()[1])
    log.append(duplicated)
    log.tool_result("toolu-1", "内容")
    log.tool_result("toolu-1", "内容")

    [turn] = reader.read(str(log.path), 0)

    assert [(event["kind"], event["response_index"]) for event in turn.events] == [
        ("assistant_message", 1),
        ("assistant_message", 1),
        ("tool_call", 1),
    ]
    assert turn.events[-1]["result"] == "内容"


def test_entries_without_message_id_are_responses_of_their_own(tmp_path):
    """缺少消息标识的助手条目以条目自身的标识区分，各算一次响应。"""
    log = TranscriptWriter(tmp_path / "s.jsonl")
    log.prompt("p1", "问题")
    for uuid, answer in (("a1", "先看看"), ("a2", "看完了")):
        log.raw(
            type="assistant",
            uuid=uuid,
            sessionId="session-test",
            message={"role": "assistant", "content": [text(answer)], "stop_reason": "end_turn"},
        )

    [turn] = reader.read(str(log.path), 0)

    assert [event["response_index"] for event in turn.events] == [1, 2]


def test_incomplete_last_line_is_not_read(tmp_path):
    """仍在写入的末行不读取，轮次的末尾停在最后一个完整行。"""
    log = TranscriptWriter(tmp_path / "s.jsonl")
    log.turn("p1")
    complete = log.path.stat().st_size
    with log.path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"type": "assistant"})[:10])

    [turn] = reader.read(str(log.path), 0)

    assert turn.end_offset == complete


def test_reading_from_cursor_ignores_entries_of_earlier_turn(tmp_path):
    """从游标读取时，第一条由人发出的消息之前的条目属于更早的轮次，不形成轮次。"""
    log = TranscriptWriter(tmp_path / "s.jsonl")
    log.prompt("p1", "问题")
    cursor = log.path.stat().st_size
    log.assistant(text("迟到的条目"), message_id="m1")
    log.turn("p2")

    turns = reader.read(str(log.path), cursor)

    assert [turn.turn_id for turn in turns] == ["p2"]


def test_last_turn_id_and_start_time(tmp_path):
    """hook 以最后开启的一轮定位刚结束的一轮；开始时间取第一个条目。"""
    log = TranscriptWriter(tmp_path / "s.jsonl")
    log.turn("p1")
    log.turn("p2")
    log.tool_result("toolu-x", "不是提问")

    assert reader.last_turn_id(str(log.path), 0) == "p2"
    assert reader.started_at(str(log.path)) == 1792569600.0
    assert reader.started_at(str(tmp_path / "missing.jsonl")) is None
