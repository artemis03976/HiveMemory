"""试验实例的驱动：导入一轮的结局分类与重试，沉淀之后等生成任务结束，以及等话题维护结束。"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from hivememory_lab import instance
from hivememory_lab.instance import InstanceClient, InstanceEndpoints, TrialInstanceError

ENDPOINTS = InstanceEndpoints(
    base_url="http://trial",
    management_token="management",
    import_token="import",
    principal_id="trial:importer",
)


def _http(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=ENDPOINTS.base_url, transport=httpx.MockTransport(handler))


def _client(http: httpx.AsyncClient) -> InstanceClient:
    return InstanceClient(http=http, endpoints=ENDPOINTS, agent_id="trial-assistant")


@pytest.fixture
def no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    async def skip(_: float) -> None:
        return None

    monkeypatch.setattr(instance.asyncio, "sleep", skip)


@pytest.mark.asyncio
async def test_import_turn_reports_unprocessable_turns_and_stops_on_other_client_errors() -> None:
    statuses = iter([422, 413, 403])

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(next(statuses), json={"detail": "bad turn"})

    async with _http(handler) as http:
        client = _client(http)
        assert (await client.import_turn("u", {}))["status"] == "rejected"
        assert (await client.import_turn("u", {}))["status"] == "rejected"
        with pytest.raises(TrialInstanceError, match="403"):
            await client.import_turn("u", {})


@pytest.mark.asyncio
async def test_import_turn_retries_server_errors_and_gives_up_after_the_last_attempt(
    no_backoff: None,
) -> None:
    statuses = iter([503, 200, *[503] * instance.IMPORT_ATTEMPTS])

    def handler(_: httpx.Request) -> httpx.Response:
        status = next(statuses)
        body = {"status": "accepted"} if status == 200 else {"detail": "busy"}
        return httpx.Response(status, json=body)

    async with _http(handler) as http:
        client = _client(http)
        assert (await client.import_turn("u", {}))["status"] == "accepted"
        with pytest.raises(TrialInstanceError, match="503"):
            await client.import_turn("u", {})


def _settle_handler(task_pages: list[list[str]]) -> Callable[[httpx.Request], httpx.Response]:
    """话题池里有两个话题，其中一个在沉淀之前已被带走；任务列表依次返回给出的几页状态。"""
    pages = iter(task_pages)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/topics":
            return httpx.Response(200, json={"topics": [{"topic_id": "t1"}, {"topic_id": "t2"}]})
        if request.url.path == "/api/v1/topics/t1/settle":
            return httpx.Response(200, json={})
        if request.url.path == "/api/v1/topics/t2/settle":
            return httpx.Response(404, json={"detail": "gone"})
        return httpx.Response(200, json={"tasks": [{"status": s} for s in next(pages)]})

    return handler


@pytest.mark.asyncio
async def test_settle_and_drain_waits_until_generation_tasks_finish(no_backoff: None) -> None:
    handler = _settle_handler([["running", "completed"], ["completed", "failed"]])

    async with _http(handler) as http:
        counts = await instance.settle_and_drain(http, {})

    assert counts == {"completed": 1, "failed": 1}


@pytest.mark.asyncio
async def test_settle_and_drain_fails_when_tasks_outlast_the_deadline(
    monkeypatch: pytest.MonkeyPatch, no_backoff: None
) -> None:
    monkeypatch.setattr(instance, "SETTLE_TIMEOUT_SECONDS", -1)
    handler = _settle_handler([["pending"]])

    async with _http(handler) as http:
        with pytest.raises(TrialInstanceError, match="1 个生成任务"):
            await instance.settle_and_drain(http, {})


def _write_events(path: Path, *events: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as file:
        for event in events:
            file.write(json.dumps(event) + "\n")


def _naming(topic_id: str, status: str) -> dict[str, Any]:
    return {"event_type": "topic.named", "topic_id": topic_id, "status": status}


def test_wait_for_maintenance_returns_once_every_started_maintenance_ended(tmp_path: Path) -> None:
    path = tmp_path / "runtime-events.jsonl"
    path.touch()
    events = instance.EventTail(path)
    _write_events(path, _naming("t1", "started"), _naming("t2", "started"))
    _write_events(path, _naming("t1", "completed"), _naming("t2", "failed"))

    waited, window = instance.wait_for_maintenance(events, limit=0, quiet=0)

    assert waited["status"] == "settled"
    assert len(window) == 4


def test_wait_for_maintenance_stops_waiting_for_retired_topics(tmp_path: Path) -> None:
    path = tmp_path / "runtime-events.jsonl"
    path.touch()
    events = instance.EventTail(path)
    retired = {"event_type": "topic.settled", "topic_id": "t1", "data": {"retired": True}}
    _write_events(path, _naming("t1", "started"), retired)

    waited, _ = instance.wait_for_maintenance(events, limit=0, quiet=0)

    assert waited["status"] == "settled"


def test_wait_for_maintenance_reports_what_is_still_running_at_the_limit(tmp_path: Path) -> None:
    path = tmp_path / "runtime-events.jsonl"
    path.touch()
    events = instance.EventTail(path)
    _write_events(path, _naming("t1", "started"))

    waited, _ = instance.wait_for_maintenance(events, limit=0, quiet=0)

    assert (waited["status"], waited["pending"]) == ("timed_out", ["topic.named t1"])
