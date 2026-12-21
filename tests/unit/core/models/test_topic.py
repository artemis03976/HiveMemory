"""TopicData 原始数据、折叠记录与构造校验单元测试。

被测对象：``TopicData`` 以交互记录与折叠记录为原始数据。
保护的契约：
- 折叠位置是全部折叠记录覆盖的交互数；折叠摘要按顺序拼接各次折叠的摘要（空的跳过），没有
  折叠时为空串；话题的 token 与快照的规模统计全部交互，折叠不让它们变小；
- 折叠记录依次拼接必须等于交互记录的前缀，沉淀覆盖的交互数不超过交互记录的长度，
  否则构造失败；
- 判空看是否接收过交互：全部折叠之后仍不为空；
- 快照带进展记录还没有覆盖到的交互中最近至多 3 轮的节选，取自交互记录（被折叠的轮次也算），
  用户消息与回复各截到固定长度，回复从最后一条助手正文开始往前取；
- 话题读取目标（打开、浏览、整轮原文与单个事件）的格式化与解析互逆，单轮范围写成一个轮号，事件
  序号按原值可以是 0；旧的进展条目句柄单独识别，其余不合写法的目标不猜测含义；
- 时间线上的话题建立时标题为“新建话题”，摘要是初始请求合并空白后的节选，没有请求时为空。
"""

import pytest
from pydantic import ValidationError

from hivememory.core.models import (
    Topic,
    TopicData,
    TopicFold,
    TopicProgressEntry,
    TopicReadTarget,
    TopicTurnExcerpt,
    TurnEvent,
    format_topic_target,
    parse_topic_target,
    topic_fold_summary,
)
from hivememory.core.models.topic import TURN_EXCERPT_MAX_CHARS
from hivememory.i18n import get_truncation_marker
from tests.helpers.sessions import make_logical_block
from tests.helpers.workspace import make_identity_scope

_TOPIC_ID = "6f1c2d3e-0a1b-4c5d-8e9f-001122334455"


def _topic(interactions=(), folds=(), progress_record=()) -> TopicData:
    return TopicData(
        topic_id="t1",
        workspace_identity=make_identity_scope(user_id="u1").workspace_identity,
        topic_title="title",
        interactions=tuple(interactions),
        folds=tuple(folds),
        last_update=1.0,
        progress_record=tuple(progress_record),
    )


def _entry(*covered, covered_until: int) -> TopicProgressEntry:
    last = covered[-1].turn
    return TopicProgressEntry(
        text="entry",
        from_turn_id=covered[0].turn.turn_id,
        to_turn_id=last.turn_id,
        to_event_seq=last.turn_events[-1].sequence,
        covered_until=covered_until,
        written_at=1.0,
    )


def _block(message: str, total_tokens: int = 10):
    return make_logical_block(message, "a", total_tokens=total_tokens)


def _fold(*blocks, summary: str) -> TopicFold:
    return TopicFold(
        folded_block_ids=tuple(block.block_id for block in blocks),
        summary=summary,
        folded_at=1.0,
    )


class TestFoldRecords:
    def test_folds_advance_the_fold_position_without_shrinking_the_topic(self):
        """折叠位置是全部折叠记录覆盖的交互数，折叠摘要按顺序拼接各次折叠的摘要，空的跳过；话题的
        token 与快照的规模统计全部交互，被折叠的轮次也算。"""
        b1, b2, b3, b4, b5 = (_block(f"q{i}", total_tokens=10 * i) for i in range(1, 6))

        topic = _topic(
            interactions=(b1, b2, b3, b4, b5),
            folds=(_fold(b1, summary=""), _fold(b2, summary="s2"), _fold(b3, summary="s3")),
        )

        snapshot = topic.to_topic_snapshot()
        assert topic.folded_until == 3
        assert topic_fold_summary(topic.folds) == "s2\n\ns3"
        assert (topic.total_tokens, snapshot.total_tokens, snapshot.block_count) == (150, 150, 5)

    def test_topic_without_folds_has_no_fold_summary(self):
        b1, b2 = _block("q1", total_tokens=5), _block("q2", total_tokens=7)

        topic = _topic(interactions=(b1, b2))

        assert topic.folded_until == 0
        assert topic_fold_summary(topic.folds) == ""
        assert topic.total_tokens == 12


class TestConstructionValidation:
    def test_folds_must_cover_a_prefix_of_interactions(self):
        """跳过折叠位置上的块去折叠，折叠记录就不再是交互记录的前缀。"""
        b1, b2 = _block("q1"), _block("q2")

        with pytest.raises(ValidationError, match="前缀"):
            _topic(interactions=(b1, b2), folds=(_fold(b2, summary="s"),))

    def test_settled_until_cannot_exceed_interactions(self):
        with pytest.raises(ValidationError, match="沉淀覆盖的交互数"):
            TopicData(
                topic_id="t1",
                workspace_identity=make_identity_scope(user_id="u1").workspace_identity,
                topic_title="title",
                interactions=(_block("q1"),),
                last_update=1.0,
                settled_until=2,
            )


class TestContentEmptiness:
    def test_topic_without_interactions_is_empty(self):
        topic = _topic()

        assert topic.is_empty is True
        assert topic.has_content is False

    def test_fully_folded_topic_keeps_its_content(self):
        """交互全部折叠之后，话题仍接收过交互，不为空。"""
        b1 = _block("q1")

        topic = _topic(interactions=(b1,), folds=(_fold(b1, summary="s1"),))

        assert topic.folded_until == 1
        assert topic.has_content is True
        assert topic.is_empty is False


class TestSnapshotTurnExcerpts:
    def test_snapshot_excerpts_the_latest_three_unrecorded_turns_including_folded_ones(self):
        """进展记录覆盖前两轮、折叠覆盖前四轮：节选是最近三轮（第 4～6 轮），第 4 轮已经折叠也在内。"""
        blocks = [_block(f"q{i}") for i in range(1, 7)]
        topic = _topic(
            interactions=blocks,
            folds=(_fold(*blocks[:4], summary="s"),),
            progress_record=(_entry(*blocks[:2], covered_until=2),),
        )

        snapshot = topic.to_topic_snapshot()

        assert snapshot.unrecorded_turn_count == 4
        assert snapshot.unrecorded_turns == (
            TopicTurnExcerpt(turn_number=4, user="q4", assistant="a"),
            TopicTurnExcerpt(turn_number=5, user="q5", assistant="a"),
            TopicTurnExcerpt(turn_number=6, user="q6", assistant="a"),
        )

    def test_snapshot_excerpts_cut_long_messages_and_skip_recorded_turns(self):
        """只剩一轮没有整理时只节选这一轮；超过 200 个字符的用户消息与回复从开头截，截掉了内容的
        地方在结尾写上截断提示。回复只取最后一条助手消息，开头不为之前的过程播报写提示。"""
        b1 = _block("q1")
        b2 = make_logical_block(
            turn_events=[
                TurnEvent(kind="user_message", sequence=0, content="问" * 250),
                TurnEvent(kind="assistant_message", sequence=1, content="先看测试"),
                TurnEvent(kind="assistant_message", sequence=2, content="答" * 201),
            ]
        )
        topic = _topic(interactions=(b1, b2), progress_record=(_entry(b1, covered_until=1),))

        (excerpt,) = topic.to_topic_snapshot().unrecorded_turns

        assert excerpt.turn_number == 2
        assert excerpt.user == "问" * 200 + "(已截断)"
        assert excerpt.assistant == "答" * 200 + "(已截断)"

    def test_snapshot_excerpts_the_last_turn_even_when_the_progress_record_covers_it(self):
        """进展记录覆盖了全部两轮，未整理轮次的节选为空；最后一轮的节选仍在，截法与未整理轮次的
        节选相同。最后一条助手消息很短时也只取它，之前的过程播报不并进来。"""
        b1 = _block("q1")
        b2 = make_logical_block(
            turn_events=[
                TurnEvent(kind="user_message", sequence=0, content="问" * 250),
                TurnEvent(kind="assistant_message", sequence=1, content="先看测试"),
                TurnEvent(kind="assistant_message", sequence=2, content="完成"),
            ]
        )
        topic = _topic(interactions=(b1, b2), progress_record=(_entry(b1, b2, covered_until=2),))

        snapshot = topic.to_topic_snapshot()

        assert snapshot.unrecorded_turns == ()
        assert snapshot.last_turn_excerpt == TopicTurnExcerpt(
            turn_number=2, user="问" * 200 + "(已截断)", assistant="完成"
        )


class TestTopicReadTarget:
    @pytest.mark.parametrize(
        "target",
        [
            TopicReadTarget(topic_id=_TOPIC_ID, mode="open"),
            TopicReadTarget(topic_id=_TOPIC_ID, mode="browse", first=21, last=25),
            TopicReadTarget(topic_id=_TOPIC_ID, mode="browse", first=24, last=24),
            TopicReadTarget(topic_id=_TOPIC_ID, mode="raw", first=24, last=24),
            TopicReadTarget(topic_id=_TOPIC_ID, mode="raw", first=23, last=25),
            TopicReadTarget(topic_id=_TOPIC_ID, mode="raw", first=24, last=24, event=0),
            TopicReadTarget(topic_id=_TOPIC_ID, mode="raw", first=24, last=24, event=7),
        ],
        ids=[
            "open",
            "browse-range",
            "browse-one-turn",
            "raw-turn",
            "raw-range",
            "raw-event-0",
            "raw-event",
        ],
    )
    def test_parse_reverses_format(self, target):
        assert parse_topic_target(format_topic_target(target)) == target

    def test_a_one_turn_range_is_written_as_a_single_turn(self):
        target = TopicReadTarget(topic_id="t1", mode="browse", first=24, last=24)

        assert format_topic_target(target) == "topic:t1#browse:24"
        assert parse_topic_target("topic:t1#browse:24-24") == target
        assert parse_topic_target("topic:t1#raw:24-24:e7") == TopicReadTarget(
            topic_id="t1", mode="raw", first=24, last=24, event=7
        )

    def test_an_old_progress_entry_handle_is_recognised_apart_from_malformed_targets(self):
        """旧的进展条目句柄单独给出原因，不把条目序号当作轮号。"""
        assert parse_topic_target("topic:t1#3") == "progress_entry"

    @pytest.mark.parametrize(
        "text",
        [
            "topic:",
            "topic:t1#browse:25-21",
            "topic:t1#browse:0-3",
            "topic:t1#browse:03",
            "topic:t1#Browse:3",
            "topic:t1#browse: 3",
            "topic:t1#browse:3-",
            "topic:t1#turn:24",
            "topic:t1#browse:24:e7",
            "topic:t1#raw:23-25:e7",
            "topic:t1#raw:24:e07",
            "topic:t1#raw:24:E7",
            "topic:t1#raw:24:e",
            "topic:t1#0",
            "topic:t 1",
            "topic:current",
            "topic:current#browse:1-5",
            "fact_x",
        ],
    )
    def test_malformed_targets_are_rejected_without_guessing(self, text):
        """倒置或从 0 起的范围、前导零、大小写不符、带空白、未知读法、浏览或跨轮范围中指定事件、
        不是话题目标，或是当前话题（不论带不带后缀）时都是写法不对。"""
        assert parse_topic_target(text) == "malformed"


class TestTopicCreate:
    def test_initial_summary_is_the_request_on_one_line_cut_to_the_excerpt_length(self):
        """建立时标题为“新建话题”；摘要把初始请求的空白合并为一行，超长时从开头截并带截断提示。"""
        workspace = make_identity_scope(user_id="u1").workspace_identity

        topic = Topic.create(
            "t1",
            workspace,
            created_at=5.0,
            initial_request="帮我比较\n两套   部署方案" + "长" * TURN_EXCERPT_MAX_CHARS,
        )

        assert (topic.topic_id, topic.workspace_identity, topic.created_at) == (
            "t1",
            workspace,
            5.0,
        )
        assert topic.topic_title == "新建话题"
        assert topic.topic_summary.startswith("帮我比较 两套 部署方案长")
        assert topic.topic_summary.endswith(get_truncation_marker())
        assert len(topic.topic_summary) == TURN_EXCERPT_MAX_CHARS + len(get_truncation_marker())

    def test_topic_without_request_has_an_empty_summary(self):
        topic = Topic.create(
            "t1",
            make_identity_scope(user_id="u1").workspace_identity,
            created_at=5.0,
            initial_request="",
        )

        assert (topic.topic_title, topic.topic_summary) == ("新建话题", "")
