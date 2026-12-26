"""按外部会话串行处理导入，关闭时等待在途请求。"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from hivememory.components.serial_gate import KeyedSerialGate
from hivememory.core.models import ActorIdentity
from hivememory.system.services.import_bus.errors import (
    ImportBusUnavailableError,
)
from hivememory.system.services.import_bus.models import (
    ImportConversationKey,
    InFlightTurn,
)


class ImportBusIngestor:
    """持有外部会话串行门和在途计数。"""

    def __init__(self) -> None:
        self._serial_gate = KeyedSerialGate[ImportConversationKey]()
        self._closed = False
        self._inflight = 0
        self._idle = asyncio.Event()
        self._idle.set()

    async def shutdown(self) -> dict[str, Any]:
        """停止接收并等待已进入串行门的请求结束。"""
        self._closed = True
        waited_requests = self._inflight
        await self._idle.wait()
        return {"waited_requests": waited_requests}

    @asynccontextmanager
    async def _serialized(
        self, turn: InFlightTurn, participant: ActorIdentity
    ) -> AsyncIterator[None]:
        """在这一轮所属外部会话的串行门内执行，并计入在途请求；关闭开始后拒绝。"""
        if self._closed:
            raise ImportBusUnavailableError(reason="shutting_down")
        key = ImportConversationKey.for_turn(participant, turn)
        self._inflight += 1
        self._idle.clear()
        try:
            async with self._serial_gate.hold(key):
                if self._closed:
                    raise ImportBusUnavailableError(reason="shutting_down")
                yield
        finally:
            self._inflight -= 1
            if not self._inflight:
                self._idle.set()


__all__ = ["ImportBusIngestor"]
