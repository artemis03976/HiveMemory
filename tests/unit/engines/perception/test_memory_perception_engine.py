"""MemoryPerceptionEngine 单元测试。

测试覆盖:
- build_block: 逻辑块只保存结局、来源身份与载荷中的事件集；token 统计等于
  整轮渲染材料的估算（工具输出按截断上限计入，能力调用的结果不计入）
- fold: 阈值边界（严格大于）、接着已有的折叠折叠除最近几轮之外的轮次、都在保留的轮次里时不折叠、
  没有写作者时拒绝

单元测试：Engine 与按规则写摘要的写作者是真实对象。
"""

import pytest
from pydantic import ValidationError

from hivememory.config.patchouli import GenerationTranscriptConfig, PerceptionEngineConfig
from hivememory.core.models import ActorIdentity, LogicalBlock, TopicFold, TurnEvent
from hivememory.core.protocol.models import InteractionPayload
from hivememory.engines.perception.fold_summary import RuleFoldSummaryWriter
from hivememory.engines.perception.material import render_turn_text
from hivememory.engines.perception.memory_perception_engine import MemoryPerceptionEngine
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


# ========== 配置契约 ==========


class TestEngineConfig:
    @pytest.mark.parametrize("retain_count", [0, -1])
    def test_public_config_rejects_non_positive_retain_count(self, retain_count):
        with pytest.raises(ValidationError):
            PerceptionEngineConfig(fold_retain_recent_blocks=retain_count)
