"""MTP READ 的输出顺序、部分缺失提示与话题目标的纠错提示。"""

from datetime import UTC, datetime

import pytest

from hivememory.agent_runtime.frame import FrameExecutionPolicy
from hivememory.agent_runtime.mtp.context import MTPExecutionContext
from hivememory.agent_runtime.mtp.runtime import KoakumaRuntime
from hivememory.core.models import IndexLayer, MemoryAtom, MemoryType, PayloadLayer
from hivememory.core.models.reference import ReferenceResolution
from hivememory.i18n import set_language
from hivememory.workspace.contracts import ResolveReferencesRequest
from tests.helpers.call import StubOperationSubmitter
from tests.helpers.memory import make_memory_metadata
from tests.helpers.workspace import make_runtime_scope


def _atom(title: str, content: str) -> MemoryAtom:
    return MemoryAtom(
        index=IndexLayer(
            title=title, summary=f"{title} summary", memory_type=MemoryType.FACT, tags=["read"]
        ),
        payload=PayloadLayer(content=content),
        meta=make_memory_metadata(
            source_agent_id="writer",
            user_id="user-1",
            updated_at=datetime.now(UTC),
            confidence_score=0.9,
        ),
    )


def _context(results: list[ReferenceResolution]) -> MTPExecutionContext:
    async def operation(request):
        """只替代 workspace 的引用解析，READ 的解析与编译保持真实。"""
        assert isinstance(request, ResolveReferencesRequest)
        return results

    return MTPExecutionContext(
        submit_operation=StubOperationSubmitter(operation=operation),
        runtime_scope=make_runtime_scope(run_id="run-1", frame_id="frame-1"),
        execution_policy=FrameExecutionPolicy.from_verbs({"READ"}),
        language="en",
    )


@pytest.mark.asyncio
async def test_read_outputs_each_alias_in_request_order_and_warns_for_missing_ones() -> None:
    results = [
        ReferenceResolution(kind="atom", atom=_atom("Second fact", "content of fact_b")),
        ReferenceResolution(kind="failed", requested_alias="draft_failed"),
        ReferenceResolution(kind="not_found", requested_alias="missing"),
        ReferenceResolution(kind="atom", atom=_atom("First fact", "content of fact_a")),
    ]

    result = await KoakumaRuntime().execute_mtp(
        "⟪ READ | [fact_b, draft_failed, missing, fact_a] ⟫", _context(results)
    )

    assert result.response_status == "success"
    content = result.response_content
    positions = [
        content.index("content of fact_b"),
        content.index("draft_failed"),
        content.index("content of fact_a"),
    ]
    assert positions == sorted(positions)
    assert "missing" in result.formatted_response


@pytest.fixture
def english():
    set_language("en")
    yield
    set_language("zh")


@pytest.mark.asyncio
@pytest.mark.usefixtures("english")
async def test_read_explains_why_a_topic_target_was_not_read() -> None:
    """未读到的话题目标在警告中附上纠错提示，而不是让读者去检索 alias。"""
    results = [
        ReferenceResolution(kind="atom", atom=_atom("First fact", "content of fact_a")),
        ReferenceResolution(kind="not_found", requested_alias="topic:t1#browse:9-12"),
    ]

    result = await KoakumaRuntime().execute_mtp(
        "⟪ READ | [fact_a, topic:t1#browse:9-12] ⟫", _context(results)
    )

    assert result.response_status == "success"
    assert "[topic:t1#browse:9-12]: [Topic Not Read]" in result.formatted_response
    assert "names turns or an event that are not in this topic" in result.formatted_response


@pytest.mark.asyncio
@pytest.mark.usefixtures("english")
async def test_read_with_only_unread_topic_targets_fails_with_their_hints() -> None:
    results = [ReferenceResolution(kind="not_found", requested_alias="topic:t1#3")]

    result = await KoakumaRuntime().execute_mtp("⟪ READ | topic:t1#3 ⟫", _context(results))

    assert result.response_status == "error"
    assert "topic:t1#3: topic:t1#3 is an old progress entry handle" in result.formatted_response
