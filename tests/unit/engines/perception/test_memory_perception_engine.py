"""MemoryPerceptionEngine 单元测试。

测试覆盖:
- build_block: 逻辑块只保存结局、来源身份与载荷中的事件集；token 统计等于
  整轮渲染材料的估算（工具输出按截断上限计入，能力调用的结果不计入）
- fold: 阈值边界（严格大于）、接着已有的折叠折叠除最近几轮之外的轮次、都在保留的轮次里时不折叠、
  没有写作者时拒绝
- plan_progress_ranges: 积量与停顿划出的边界与原因、两个阈值都是严格大于、时间差为负不算停顿、超长
  单轮不切开、同一轮几个条件成立只划一段、明确截止只结束尾段、逐轮检查与一次检查积压划出同样的范围、
  位置不连续或截止不是末轮时拒绝

单元测试：Engine 与按规则写摘要的写作者是真实对象。
"""

import pytest
from pydantic import ValidationError

from hivememory.config.patchouli import GenerationTranscriptConfig, PerceptionEngineConfig
from hivememory.core.models import (
    ActorIdentity,
    InteractionMeasure,
    LogicalBlock,
    TopicFold,
    TurnEvent,
)
from hivememory.core.protocol.models import InteractionPayload
from hivememory.engines.perception.fold_summary import RuleFoldSummaryWriter
from hivememory.engines.perception.material import render_turn_text
from hivememory.engines.perception.memory_perception_engine import MemoryPerceptionEngine
from hivememory.engines.perception.models import ProgressRange
from hivememory.utils.token_estimator import estimate_tokens
from tests.helpers.sessions import make_interaction_payload, make_logical_block


def _identity():
    return ActorIdentity(user_id="u1", agent_id="a1")


def _payload(*events: TurnEvent, user: str = "q") -> InteractionPayload:
    """以用户消息开头，其后是给出的事件。"""
    return make_interaction_payload(
        turn_events=[TurnEvent(kind="user_message", sequence=0, content=user), *events]
    )


def _engine(**transcript_limits) -> MemoryPerceptionEngine:
    return MemoryPerceptionEngine(
        config=PerceptionEngineConfig(fold_token_threshold=100),
        transcript_config=GenerationTranscriptConfig(**transcript_limits),
    )


def _bash(result: str, *, thought: str = "先跑测试") -> InteractionPayload:
    """一轮外部工具交互：一条思考与一次带结局的 Bash 调用。"""
    return _payload(
        TurnEvent(kind="thought", sequence=1, content=thought),
        TurnEvent(
            kind="tool_call",
            sequence=2,
            content="",
            action_id="toolu-1",
            tool_name="Bash",
            tool_args={"command": "pytest -q"},
            status="success",
            result=result,
        ),
    )


def _read(result: str) -> InteractionPayload:
    """一轮能力调用：读取一条记忆，结果是取回的正文。"""
    return _payload(
        TurnEvent(
            kind="tool_call",
            sequence=1,
            content="",
            action_id="a1",
            verb="READ",
            targets=("alias_x",),
            status="success",
            result=result,
        ),
    )


# ========== build_block：结构化摄入 ==========


class TestBuildBlock:
    def test_block_keeps_events_outcome_and_identity_only(self):
        """逻辑块只保存事件集与结局；用户消息与回复正文从事件读取。"""
        payload = make_interaction_payload("hello", "clean reply", outcome="cancelled")

        block = _engine().build_block(payload, _identity())

        assert block.turn_events == tuple(payload.turn_events)
        assert (block.turn.outcome, block.identity) == ("cancelled", _identity())
        assert (block.user_message, block.reply_text) == ("hello", "clean reply")

    def test_total_tokens_estimate_the_rendered_turn_material(self):
        """块的 token 统计就是整轮渲染材料的估算，与生成看到的材料一致。"""
        engine = _engine(max_result_chars=200)
        payload = _bash("x" * 5_000)

        block = engine.build_block(payload, _identity())

        assert block.total_tokens == estimate_tokens(
            render_turn_text(payload.turn_events, GenerationTranscriptConfig(max_result_chars=200))
        )


class TestRenderedMaterialTokens:
    def test_external_tool_output_counts_only_up_to_transcript_limits(self):
        """工具结果按材料的单条上限计入：超出上限的部分不再增加统计。"""
        engine = _engine(max_result_chars=200)

        long_output = engine.build_block(_bash("x" * 5_000), _identity())
        longer_output = engine.build_block(_bash("x" * 50_000), _identity())
        no_actions = engine.build_block(make_interaction_payload("q", "a"), _identity())

        assert long_output.total_tokens == longer_output.total_tokens
        assert long_output.total_tokens > no_actions.total_tokens

    def test_capability_results_do_not_add_tokens(self):
        """能力调用只有一行摘要：取回的记忆正文多长都不进入统计。"""
        engine = _engine()

        short = engine.build_block(_read("短"), _identity())
        long = engine.build_block(_read("已有记忆正文" * 200), _identity())

        assert short.total_tokens == long.total_tokens

    def test_fold_threshold_counts_rendered_thoughts_and_tool_results(self):
        """折叠阈值按材料触发：短问答加一段工具输出即可越过阈值。"""
        engine = _engine()

        with_output = engine.build_block(_bash("collected 120 items, 3 failed " * 20), _identity())
        messages_only = engine.build_block(make_interaction_payload("q", "a"), _identity())

        threshold = engine.config.fold_token_threshold
        assert with_output.total_tokens > threshold >= messages_only.total_tokens


# ========== fold：一次性沉淀的折叠 ==========


def _turns(count: int) -> tuple[LogicalBlock, ...]:
    """各 10 token 的若干轮，第 i 轮（从 1 数）的用户消息是 ``q{i}``。"""
    return tuple(
        make_logical_block(f"q{index}", "a", total_tokens=10) for index in range(1, count + 1)
    )


def _earlier_fold(*blocks: LogicalBlock) -> TopicFold:
    return TopicFold(
        folded_block_ids=tuple(block.block_id for block in blocks),
        summary="较早的摘要",
        folded_at=0.0,
    )


def _folding_engine(threshold: int, retain: int = 1) -> MemoryPerceptionEngine:
    return MemoryPerceptionEngine(
        config=PerceptionEngineConfig(
            fold_token_threshold=threshold, fold_retain_recent_blocks=retain
        ),
        fold_summary_writer=RuleFoldSummaryWriter(),
    )


class TestFold:
    @pytest.mark.asyncio
    async def test_text_after_the_last_fold_at_the_threshold_is_not_folded(self):
        """第一轮已经折叠，之后三轮共 30 token，恰好等于阈值：严格大于才折叠，这里不折叠。"""
        turns = _turns(4)

        fold = await _folding_engine(threshold=30).fold(turns, (_earlier_fold(turns[0]),))

        assert fold is None

    @pytest.mark.asyncio
    async def test_over_the_threshold_folds_all_but_the_recent_turns_after_the_earlier_folds(self):
        """第一轮已经折叠，之后三轮超过阈值：接着已有的折叠，折叠除最近一轮之外的第 2、3 轮，摘要
        从第 2 轮编号。"""
        turns = _turns(4)

        fold = await _folding_engine(threshold=25).fold(turns, (_earlier_fold(turns[0]),))

        assert fold.folded_block_ids == (turns[1].block_id, turns[2].block_id)
        assert fold.summary.splitlines()[0] == "## 第 2–3 轮"

    @pytest.mark.asyncio
    async def test_over_the_threshold_but_only_retained_turns_is_not_folded(self):
        """超过阈值的原文都在保留的最近几轮里：没有可折叠的轮次。"""
        turns = _turns(2)

        fold = await _folding_engine(threshold=5, retain=2).fold(turns, ())

        assert fold is None

    @pytest.mark.asyncio
    async def test_fold_without_a_summary_writer_is_rejected(self):
        """没有装配折叠摘要的写作者（馆长或提取器关闭）时不提供折叠。"""
        engine = MemoryPerceptionEngine(config=PerceptionEngineConfig(fold_token_threshold=1))

        with pytest.raises(RuntimeError, match="no fold summary writer"):
            await engine.fold(_turns(3), ())


# ========== 进展范围 ==========

_AFTER_SECONDS = 1800
_AFTER_TOKENS = 32768
_MINUTE = 60.0

# 第 9～10 轮相隔 5 分钟，共 7,000；第 11 轮在停顿 55 分钟后到达；第 11～14 轮其间没有长停顿。
_TIMELINE = (
    InteractionMeasure(9, 0.0, 3500),
    InteractionMeasure(10, 5 * _MINUTE, 3500),
    InteractionMeasure(11, 60 * _MINUTE, 12000),
    InteractionMeasure(12, 61 * _MINUTE, 15000),
    InteractionMeasure(13, 62 * _MINUTE, 9000),
    InteractionMeasure(14, 63 * _MINUTE, 2000),
)


def _plan(
    measures, *, observed_at: float, force_through: int | None = None
) -> list[tuple[int, int, str]]:
    ranges = MemoryPerceptionEngine(PerceptionEngineConfig()).plan_progress_ranges(
        measures,
        observed_at=observed_at,
        after_seconds=_AFTER_SECONDS,
        after_tokens=_AFTER_TOKENS,
        force_through=force_through,
    )
    return [(item.first_position, item.last_position, item.reason) for item in ranges]


class TestPlanProgressRanges:
    def test_a_pause_and_the_volume_close_ranges_and_the_open_tail_waits(self):
        """第 10 轮之后停了 55 分钟；第 11～13 轮积到 36,000；第 14 轮刚收到，既没停够也没积够。"""
        assert _plan(_TIMELINE, observed_at=63 * _MINUTE) == [
            (9, 10, "idle_timeout"),
            (11, 13, "volume_threshold"),
        ]

    def test_an_explicit_cut_closes_only_the_tail(self):
        assert _plan(_TIMELINE, observed_at=63 * _MINUTE, force_through=14) == [
            (9, 10, "idle_timeout"),
            (11, 13, "volume_threshold"),
            (14, 14, "explicit"),
        ]

    def test_the_tail_closes_once_the_observation_has_waited_past_the_threshold(self):
        measures = _TIMELINE[:2]

        assert _plan(measures, observed_at=5 * _MINUTE + _AFTER_SECONDS) == []
        assert _plan(measures, observed_at=5 * _MINUTE + _AFTER_SECONDS + 1) == [
            (9, 10, "idle_timeout")
        ]

    def test_the_volume_threshold_is_strictly_exceeded(self):
        """两轮恰好积到阈值不止住，第三轮的一个 token 越过阈值，止于越过的这一轮。"""
        measures = (
            InteractionMeasure(1, 0.0, _AFTER_TOKENS - 1),
            InteractionMeasure(2, 1.0, 1),
            InteractionMeasure(3, 2.0, 1),
        )

        assert _plan(measures, observed_at=2.0) == [(1, 3, "volume_threshold")]

    def test_an_oversized_turn_stays_whole_and_the_next_range_starts_after_it(self):
        measures = (
            InteractionMeasure(1, 0.0, 100),
            InteractionMeasure(2, 1.0, 10 * _AFTER_TOKENS),
            InteractionMeasure(3, 2.0, 100),
        )

        ranges = MemoryPerceptionEngine(PerceptionEngineConfig()).plan_progress_ranges(
            measures, observed_at=2.0, after_seconds=_AFTER_SECONDS, after_tokens=_AFTER_TOKENS
        )

        assert ranges == (ProgressRange(1, 2, "volume_threshold", 100 + 10 * _AFTER_TOKENS),)

    def test_a_turn_closing_on_volume_and_pause_together_closes_once_as_volume(self):
        measures = (
            InteractionMeasure(1, 0.0, _AFTER_TOKENS + 1),
            InteractionMeasure(2, _AFTER_SECONDS + 1, 1),
        )

        assert _plan(measures, observed_at=_AFTER_SECONDS + 1) == [(1, 1, "volume_threshold")]

    def test_a_clock_moving_backwards_is_no_pause(self):
        """第 2 轮的接收时间早于第 1 轮，观察时刻也早于末轮：都不算停顿，轮次仍按位置排列。"""
        measures = (
            InteractionMeasure(1, 10_000.0, 1),
            InteractionMeasure(2, 0.0, 1),
        )

        assert _plan(measures, observed_at=-10_000.0) == []

    def test_checking_turn_by_turn_gives_the_ranges_of_one_backlog_check(self):
        """逐轮检查：每收到一轮、以及第 10 轮之后停满 35 分钟时各检查一次，只交入已安排位置之后已收到
        的各轮，接纳的范围推进已安排位置。最后在第 14 轮之后 40 分钟检查。一次检查积压只在最后检查。
        两种方式划出同样的范围。"""
        engine = MemoryPerceptionEngine(PerceptionEngineConfig())
        final = 63 * _MINUTE + 40 * _MINUTE
        observations = sorted(
            {m.received_at for m in _TIMELINE} | {5 * _MINUTE + 35 * _MINUTE, final}
        )
        realtime: list[ProgressRange] = []
        scheduled = 8
        for observed_at in observations:
            pending = [
                m for m in _TIMELINE if m.received_at <= observed_at and m.position > scheduled
            ]
            if not pending:
                continue
            ranges = engine.plan_progress_ranges(
                pending,
                observed_at=observed_at,
                after_seconds=_AFTER_SECONDS,
                after_tokens=_AFTER_TOKENS,
            )
            realtime.extend(ranges)
            if ranges:
                scheduled = ranges[-1].last_position

        backlog = engine.plan_progress_ranges(
            _TIMELINE, observed_at=final, after_seconds=_AFTER_SECONDS, after_tokens=_AFTER_TOKENS
        )

        assert tuple(realtime) == backlog
        assert [(r.first_position, r.last_position) for r in backlog] == [
            (9, 10),
            (11, 13),
            (14, 14),
        ]

    @pytest.mark.parametrize(
        ("measures", "force_through"),
        [
            ((InteractionMeasure(1, 0.0, 1), InteractionMeasure(3, 1.0, 1)), None),
            ((InteractionMeasure(1, 0.0, 1), InteractionMeasure(2, 1.0, 1)), 1),
        ],
        ids=["gap-in-positions", "cut-before-the-last-turn"],
    )
    def test_measures_that_break_the_contract_are_rejected(self, measures, force_through):
        with pytest.raises(ValueError):
            _plan(measures, observed_at=1.0, force_through=force_through)


# ========== 配置契约 ==========


class TestEngineConfig:
    @pytest.mark.parametrize("retain_count", [0, -1])
    def test_public_config_rejects_non_positive_retain_count(self, retain_count):
        with pytest.raises(ValidationError):
            PerceptionEngineConfig(fold_retain_recent_blocks=retain_count)
