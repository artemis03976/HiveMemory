"""Qdrant 客户端的构建，以及调用边界上已知故障的归类。

构建客户端时 SDK 在后台线程里向服务查询一次版本以核对兼容性，构建本身先返回，服务不可达时只
告警；构建返回不说明服务可用，第一次调用时才报告故障。连接、传输与服务端响应失败报告为 ``StorageOfflineError``；SDK 包装的程序错误
按原样抛出，取消照常传播。
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import httpx
from grpc import RpcError  # type: ignore[import-untyped]  # SDK 未提供类型标记。
from pydantic import ValidationError
from qdrant_client import AsyncQdrantClient
from qdrant_client.common.client_exceptions import ResourceExhaustedResponse
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from hivememory.config.patchouli import QdrantConfig
from hivememory.core.errors import StorageOfflineError


def create_client(config: QdrantConfig) -> AsyncQdrantClient:
    api_key = config.api_key.strip() if config.api_key and config.api_key.strip() else None
    return AsyncQdrantClient(
        host=config.host,
        port=config.port,
        grpc_port=config.grpc_port,
        prefer_grpc=config.prefer_grpc,
        timeout=config.timeout,
        api_key=api_key,
    )


@contextmanager
def qdrant_call(operation: str) -> Iterator[None]:
    """把一次 SDK 调用的已知故障转为 ``StorageOfflineError``；不承诺写入没有发生。"""
    try:
        yield
    except (
        OSError,
        httpx.TransportError,
        RpcError,
        ResponseHandlingException,
        UnexpectedResponse,
        ResourceExhaustedResponse,
    ) as error:
        if isinstance(error, ResponseHandlingException) and not isinstance(
            error.source, (OSError, httpx.TransportError, ValidationError)
        ):
            # SDK 会包装任意异常，包装本身不说明是服务故障；接线与程序错误保留原来的类型。
            raise error.source from error
        raise StorageOfflineError(details={"resource": "qdrant", "operation": operation}) from error


__all__ = ["create_client", "qdrant_call"]
