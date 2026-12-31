"""ShortTermFamiliar：在局部总线上交付短期进展库的读取，以及按给定范围写一条进展。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import BaseModel, StringConstraints

from hivememory.components.bus.async_bus import AsyncSystemBus
from hivememory.core.models import WorkspaceIdentity
from hivememory.engines.generation import Librarian
from hivememory.engines.memory_compiler import compile_progress_material
from hivememory.i18n import get_progress_record_prompt_text
from hivememory.memory_library.short_term.models import ProgressEntry, check_progress_start
from hivememory.memory_library.short_term.store import ShortTermMemoryStore
from hivememory.memory_library.topics.models import TopicInteraction
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes as R
from hivememory.patchouli.contracts.progress_tasks import ProgressTask

if TYPE_CHECKING:
    from hivememory.infrastructure.llm.base import LLMRequestParams


class ProgressOutput(BaseModel):
    """写一条进展时模型交回的结构：正文去除首尾空白后非空。"""

    entry: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ShortTermFamiliar:
    """短期进展库在局部总线上的入口；归属核对与没有进展时的回答都沿用库的语义。

    写作在领取任务时取材：取当时已有的全部进展作背景，经局部总线读这一段的整轮，同一份原文既交给
    模型也交给追加。写作者只决定正文，编号、覆盖范围与原文依据由短期库确定。
    """

    def __init__(
        self,
        store: ShortTermMemoryStore | None,
        *,
        bus: AsyncSystemBus,
        librarian: Librarian | None,
        params: LLMRequestParams | None,
        timeout: float,
    ) -> None:
        # 没有装配进展库时为空，这时不挂载这里的任何入口；没有装配写作时馆长与请求参数为空，
        # 不挂载写作入口。
        self._store = store
        self._bus = bus
        self._librarian = librarian
        self._params = params
        self._timeout = timeout

    async def last_positions(
        self, *, belong_to: WorkspaceIdentity, topic_ids: tuple[str, ...]
    ) -> dict[str, int]:
        """各话题的进展已经覆盖到的位置，一次批量读出；还没有进展的话题为 0。"""
        assert self._store is not None
        return self._store.last_positions(belong_to, topic_ids)

    async def list_entries(
        self,
        *,
        belong_to: WorkspaceIdentity,
        topic_id: str,
        first_entry: int | None,
        last_entry: int | None,
    ) -> tuple[ProgressEntry, ...]:
        """一个话题按编号闭区间依次的进展条目，沿用库的区间读取与归属核对。"""
        assert self._store is not None
        return self._store.list_entries(
            belong_to, topic_id, first_entry=first_entry, last_entry=last_entry
        )

    async def write_progress(self, *, task: ProgressTask) -> ProgressEntry:
        """把任务的一段整轮写成下一条进展，只调用一次模型。

        先用已有进展的末条核对任务从哪里接上：错位的任务缺了中间的背景，不读原文也不调用模型。
        模型调用期间别人可能已经接上同一末端，追加时由库在写事务里再核对一次。模型调用或解析
        失败时不追加。存储错误原样传出，写入失败时可能无法确认是否已经生效。
        """
        store, librarian, params = self._store, self._librarian, self._params
        assert store is not None and librarian is not None and params is not None
        owner, topic_id = task.belong_to, task.topic_id
        entries = store.list_entries(owner, topic_id)
        check_progress_start(entries[-1].last_position if entries else 0, task.first_position)
        rows = await self._bus.request(
            R.TOPIC_GET_INTERACTIONS,
            belong_to=owner,
            topic_id=topic_id,
            first_position=task.first_position,
            last_position=task.last_position,
        )
        result = await librarian.generate(
            _progress_messages(entries, rows),
            params=params,
            output=ProgressOutput,
            timeout=self._timeout,
        )
        return store.append_entry(owner, topic_id, rows, text=result.entry)


def _progress_messages(
    entries: Sequence[ProgressEntry], rows: Sequence[TopicInteraction]
) -> list[dict[str, Any]]:
    """系统提示词，与写着已有进展和这段原文的用户提示词；还没有进展时写占位说明。"""
    previous, turns = compile_progress_material(entries, rows)
    body = get_progress_record_prompt_text("user_prompt").format(
        previous_record=previous or get_progress_record_prompt_text("previous_record_empty"),
        interactions=turns,
    )
    return [
        {"role": "system", "content": get_progress_record_prompt_text("system_prompt")},
        {"role": "user", "content": body},
    ]


__all__ = ["ShortTermFamiliar"]
