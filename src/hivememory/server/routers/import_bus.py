"""导入请求的传输大小限制。"""

from collections.abc import Callable, Coroutine
from typing import Any

from fastapi import Request, Response
from fastapi.routing import APIRoute

from hivememory.server.deps import (
    get_import_request_limit,
)
from hivememory.server.error_handlers import APIError


class BodyLimitedRoute(APIRoute):
    """在框架读取并解析请求体之前，按 ``import_bus.max_request_bytes`` 拒绝过大的请求。

    声明的 Content-Length 超过上限时不读取请求体；没有声明长度时边读边计数，
    超过上限即停止读取。两种情况都以 413 拒绝：过大的轮次重发也不会变小，
    是不可重试的拒绝，连接器记录后继续处理后续轮次。读完的请求体交还给
    框架，不再读取第二次。
    """

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def limited_handler(request: Request) -> Response:
            limit_provider = request.app.dependency_overrides.get(
                get_import_request_limit, get_import_request_limit
            )
            limit = limit_provider()
            declared = request.headers.get("content-length")
            if declared is not None and declared.isdigit() and int(declared) > limit:
                raise APIError("request.body_too_large")
            received = bytearray()
            async for chunk in request.stream():
                received.extend(chunk)
                if len(received) > limit:
                    raise APIError("request.body_too_large")
            request._body = bytes(received)
            return await handler(request)

        return limited_handler
