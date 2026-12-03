"""
GenerationTranscriptBuilder — 记忆生成视图构建器

职责:
    从 LogicalBlock 列表构建"记忆生成视图"（GenerationContext）。
    该视图保留语义摘要与过程中的事实材料，供 GenerationEngine 提取记忆。

与 HistoryTranscriptBuilder 的区别:
    - HistoryTranscriptBuilder: 历史消息视图，还原模型当时看到的完整上下文
    - GenerationTranscriptBuilder: 记忆生成视图，只截断工具结果的过程材料，适合记忆提取

每轮的材料由感知层唯一的渲染函数从事件集得到（``engines.perception.material``）：
助手正文与动作按出现顺序穿插，能力调用只有一行摘要、不渲染取回的记忆，只有
外部工具的结果按上限截断。每轮按感知层的切段规则分段
（``engines.perception.segments``），材料在每段之前印出段标签，供模型引用；
段标签只出现在送给模型的生成材料中，token 估算、折叠摘要与历史转写都不带。
这里负责组装进展记录（主动写入的背景）、折叠摘要（一次性沉淀）与各轮次，以及馆长按目录读取时
的目录、未整理部分与目录各条的页。
"""

from collections.abc import Sequence
from dataclasses import dataclass

from hivememory.config.patchouli import GenerationTranscriptConfig
from hivememory.core.models import LogicalBlock, TopicProgressEntry
from hivememory.engines.generation.models import (
    GenerationContext,
    GenerationSegment,
    GenerationTurn,
    LabeledMaterial,
    LibrarianMaterial,
    segment_label,
)
from hivememory.engines.perception.material import format_turn_material, render_turn_material
from hivememory.engines.perception.segments import segment_turn
from hivememory.utils.token_estimator import estimate_tokens

# 馆长读回目录的一条时一页最多的估算 token，是随附配置中进展记录阈值的两倍：按量写的一条覆盖
# 阈值以上再加最后一轮，正常一页就装下；超过的是单轮很大，或写进展记录失败之后一条覆盖了更长的
# 一段，这时才分页，一次工具结果不至于大到装不下。
ENTRY_PAGE_MAX_TOKENS = 65_536


@dataclass(frozen=True)
class _Piece:
    """材料中一段渲染好的文本：所在的轮、这一段第一个事件的序号与段标签。

    ``turn_position`` 是这一轮在上下文中的位置（从 1 起）。第一段的文本带轮首（轮次号与结局
    标注）；没有段的轮次（升级前保存的生成任务）整轮一段，没有标签，从序号 0 的用户消息开始。
    """

    turn_position: int
    turn_id: str
    first_sequence: int
    label: str | None
    text: str


class GenerationTranscriptBuilder:
    """
    记忆生成视图构建器

    无状态。将 LogicalBlock 列表 + fold_summary 转换为 GenerationContext，
    工具结果按 ``config`` 的上限截断；同时提供 build_transcript() 将
    GenerationContext 渲染为 LLM 可用的文本（渲染不再截断），以及
    build_librarian_material() 组装馆长按目录读取的材料。
    """

    def __init__(self, config: GenerationTranscriptConfig | None = None) -> None:
        self._config = config or GenerationTranscriptConfig()

    def build_context(
        self,
        blocks: Sequence[LogicalBlock],
        fold_summary: str = "",
    ) -> GenerationContext:
        """
        从 LogicalBlock 列表构建 GenerationContext。

        Args:
            blocks: LogicalBlock 列表（按时间正序）
            fold_summary: 折叠摘要

        Returns:
            GenerationContext: 结构化的记忆生成视图
        """
        return GenerationContext(
            fold_summary=fold_summary,
            turns=[self._block_to_turn(block) for block in blocks],
        )

    def build_transcript(
        self,
        context: GenerationContext,
        progress_record: Sequence[TopicProgressEntry] = (),
    ) -> str:
        """
        将 GenerationContext 渲染为 LLM 可用的文本（送入 {transcript} 占位符）。

        ``progress_record`` 是主动写入的背景：话题的进展记录各条按顺序、原样给出，作为一节放在
        各轮之前；这一节没有段标签，不可引用。一次性沉淀的上下文带折叠摘要、不带进展记录，
        同样放在各轮之前。

        格式:
            [Topic Progress Record]
            - {entry.text}

            - {entry.text}

            [Folded Earlier Turns]
            {fold_summary}

            [Turn 1]
            [Segment 1.1]
            [User]: ...
            - THOUGHT: ...
            - SEARCH: "..."
            [Segment 1.2]
            [Assistant]: ...
            - TOOL: Bash {"command": "pytest -q"}
              RESULT (error): ...
            [Segment 1.3]
            [Assistant]: ...

        Args:
            context: GenerationContext 对象
            progress_record: 主动写入时话题的进展记录

        Returns:
            str: 渲染后的 transcript 文本
        """
        transcript = _with_fold_summary(context.fold_summary, _join(_pieces(context)))
        if not progress_record:
            return transcript
        record = "\n\n".join(f"- {entry.text}" for entry in progress_record)
        sections = [f"[Topic Progress Record]\n{record}"]
        if transcript:
            sections.append(transcript)
        return "\n\n".join(sections)

    def build_librarian_material(
        self, context: GenerationContext, progress_record: Sequence[TopicProgressEntry]
    ) -> LibrarianMaterial:
        """组装馆长的材料：目录、未整理的原始交互记录与目录各条覆盖的原文。

        ``context`` 是话题的全部交互，不带折叠摘要，目录各项的轮次与段标签都按它计；没有进展
        记录时目录为空，未整理部分就是全部交互的整段材料。

        - 每条按记下的区间找到它覆盖的段：从 ``from_turn_id`` 那一轮的第一段起，到 ``to_turn_id``
          那一轮为止，末轮只取起点不在 ``to_event_seq`` 之后的段；不按覆盖的轮数找；
        - 目录一项写编号 ``#n``、覆盖的轮次与原样的正文；
        - 未整理部分是最后一条覆盖之后的段，渲染与整段材料相同；全部轮次都已覆盖时为空。

        Raises:
            ValueError: 进展记录的一条指回的区间不在材料中
        """
        pieces = _pieces(context)
        toc: list[str] = []
        entries: list[tuple[LabeledMaterial, ...]] = []
        unrecorded_from = 0
        for number, entry in enumerate(progress_record, 1):
            first, last = _entry_span(pieces, entry)
            covered = pieces[first : last + 1]
            toc.append(
                f"#{number} · turns {covered[0].turn_position}–{covered[-1].turn_position}\n"
                f"{entry.text}"
            )
            entries.append(_pages(covered))
            unrecorded_from = last + 1
        unrecorded = pieces[unrecorded_from:]
        return LibrarianMaterial(
            toc="\n\n".join(toc),
            unrecorded=LabeledMaterial(
                text=_join(unrecorded),
                labels=_labels(unrecorded),
            ),
            entries=tuple(entries),
        )

    # ============ 内部方法 ============

    def _block_to_turn(self, block: LogicalBlock) -> GenerationTurn:
        """将单个 LogicalBlock 转换为 GenerationTurn。

        渲染是逐个事件进行的，逐段渲染再拼接与整轮渲染得到同样的条目。
        """
        events = block.turn_events
        entries: list[str] = []
        segments: list[GenerationSegment] = []
        for segment in segment_turn(events):
            rendered = render_turn_material(
                [
                    event
                    for event in events
                    if segment.first_sequence <= event.sequence <= segment.last_sequence
                ],
                self._config,
            )
            entries.extend(rendered)
            segments.append(
                GenerationSegment(
                    first_sequence=segment.first_sequence,
                    last_sequence=segment.last_sequence,
                    entry_count=len(rendered),
                )
            )
        return GenerationTurn(
            turn_id=block.turn.turn_id,
            outcome=block.turn.outcome,
            user_message=block.user_message,
            material_entries=entries,
            segments=segments,
            identity=block.identity,
        )


def _pieces(context: GenerationContext) -> list[_Piece]:
    """把上下文的各轮按段渲染，按顺序排列。"""
    return [
        piece
        for position, turn in enumerate(context.turns, 1)
        for piece in _turn_pieces(position, turn)
    ]


def _turn_pieces(position: int, turn: GenerationTurn) -> list[_Piece]:
    """渲染单轮材料的各段；结局不是 completed 时在轮首标注，每段之前印出段标签。

    第一段带轮首并从用户消息开始，各段以换行拼起来就是整轮材料。没有段的轮次（升级前保存的
    生成任务）整轮一段，不印标签。
    """
    header = [f"[Turn {position}]"]
    if turn.outcome != "completed":
        header.append(f"[Outcome: {turn.outcome}] This turn did not complete normally.")
    if not turn.segments:
        text = format_turn_material(turn.user_message, turn.material_entries)
        return [_Piece(position, turn.turn_id, 0, None, "\n".join([*header, text]))]
    pieces: list[_Piece] = []
    start = 0
    for number, segment in enumerate(turn.segments, 1):
        entries = turn.material_entries[start : start + segment.entry_count]
        start += segment.entry_count
        label = segment_label(position, number)
        lines = [*header] if number == 1 else []
        lines.append(f"[Segment {label}]")
        if number == 1:
            lines.append(format_turn_material(turn.user_message, entries))
        else:
            lines.extend(entries)
        pieces.append(
            _Piece(position, turn.turn_id, segment.first_sequence, label, "\n".join(lines))
        )
    return pieces


def _join(pieces: Sequence[_Piece]) -> str:
    """把相邻的段拼成材料：同一轮的段之间换一行，轮与轮之间空一行，与整段材料的写法相同。"""
    parts: list[str] = []
    for index, piece in enumerate(pieces):
        if index:
            same_turn = piece.turn_position == pieces[index - 1].turn_position
            parts.append("\n" if same_turn else "\n\n")
        parts.append(piece.text)
    return "".join(parts)


def _with_fold_summary(fold_summary: str, turns: str) -> str:
    """有折叠摘要时把它放在各轮之前。"""
    sections = [f"[Folded Earlier Turns]\n{fold_summary}"] if fold_summary else []
    if turns:
        sections.append(turns)
    return "\n\n".join(sections)


def _labels(pieces: Sequence[_Piece]) -> frozenset[str]:
    return frozenset(piece.label for piece in pieces if piece.label is not None)


def _entry_span(pieces: Sequence[_Piece], entry: TopicProgressEntry) -> tuple[int, int]:
    """进展记录的一条覆盖的段在 ``pieces`` 中的首尾位置，都包含在内。

    沉淀材料来自话题的同一份交互记录，条目与交互一致由话题的校验保证；找不到时显式失败，
    不猜测覆盖的范围。
    """
    first = next(
        (index for index, piece in enumerate(pieces) if piece.turn_id == entry.from_turn_id),
        None,
    )
    last = next(
        (
            index
            for index in reversed(range(len(pieces)))
            if pieces[index].turn_id == entry.to_turn_id
            and pieces[index].first_sequence <= entry.to_event_seq
        ),
        None,
    )
    if first is None or last is None or first > last:
        raise ValueError("进展记录的一条指回的区间不在生成材料中")
    return first, last


def _pages(pieces: Sequence[_Piece]) -> tuple[LabeledMaterial, ...]:
    """一条覆盖的段按估算的 token 装页，估算按段计再相加。

    一页尽量多装几段，加上下一段会超过 ``ENTRY_PAGE_MAX_TOKENS`` 时另起一页；单独一段就超过
    上限时独占一页。每页至少一段，一个段总是完整地落在某一页上；一轮跨页时，后一页从它的下一段的
    段标签开始。一条不超过上限时只有一页，就是它的全部原文。
    """
    pages: list[list[_Piece]] = [[]]
    page_tokens = 0
    for piece in pieces:
        tokens = estimate_tokens(piece.text)
        if pages[-1] and page_tokens + tokens > ENTRY_PAGE_MAX_TOKENS:
            pages.append([])
            page_tokens = 0
        pages[-1].append(piece)
        page_tokens += tokens
    return tuple(LabeledMaterial(text=_join(page), labels=_labels(page)) for page in pages)


__all__ = ["ENTRY_PAGE_MAX_TOKENS", "GenerationTranscriptBuilder"]
