"""Topics 路由 — 话题管理"""

from fastapi import APIRouter, Depends

from hivememory.core.access import WorkingActor
from hivememory.server.deps import get_request_actor, get_root_topic_service
from hivememory.server.error_handlers import error_responses
from hivememory.server.models.topic import (
    ActiveTopicListResponse,
    ActiveTopicResponse,
    TopicDeleteResponse,
    TopicDetailResponse,
    TopicSettleResponse,
)
from hivememory.workspace.capability.root.topic import RootTopicService

router = APIRouter(responses=error_responses(400, 403, 404, 409, 422, 500, 503), tags=["topics"])


@router.get("/topics", response_model=ActiveTopicListResponse)
async def list_topics(
    actor: WorkingActor = Depends(get_request_actor),
    service: RootTopicService = Depends(get_root_topic_service),
) -> ActiveTopicListResponse:
    """经 root API 获取目标 Workspace 的活跃话题列表。"""
    snapshots = await service.list_active_topics(
        target_workspace=actor.workspace,
        actor=actor,
    )
    return ActiveTopicListResponse(
        topics=[ActiveTopicResponse.from_domain(snapshot) for snapshot in snapshots]
    )


@router.get("/topics/{topic_id}", response_model=TopicDetailResponse)
async def get_topic_detail(
    topic_id: str,
    actor: WorkingActor = Depends(get_request_actor),
    service: RootTopicService = Depends(get_root_topic_service),
) -> TopicDetailResponse:
    """经 root API 读取单个话题的详情；话题不存在或不属于目标 Workspace 时返回 404。"""
    detail = await service.get_topic_detail(
        target_workspace=actor.workspace,
        topic_id=topic_id,
        actor=actor,
    )
    return TopicDetailResponse.from_domain(detail)


@router.post("/topics/{topic_id}/settle", response_model=TopicSettleResponse)
async def settle_topic(
    topic_id: str,
    actor: WorkingActor = Depends(get_request_actor),
    service: RootTopicService = Depends(get_root_topic_service),
) -> TopicSettleResponse:
    """经 root API 手动沉淀并退役话题。"""
    result = await service.settle_and_retire_topic(
        target_workspace=actor.workspace,
        topic_id=topic_id,
        actor=actor,
    )
    return TopicSettleResponse.from_domain(result)


@router.delete("/topics/{topic_id}", response_model=TopicDeleteResponse)
async def delete_topic(
    topic_id: str,
    actor: WorkingActor = Depends(get_request_actor),
    service: RootTopicService = Depends(get_root_topic_service),
) -> TopicDeleteResponse:
    """经 root API 从话题池删除话题，不沉淀、不写入记忆。"""
    result = await service.delete_topic(
        target_workspace=actor.workspace,
        topic_id=topic_id,
        actor=actor,
    )
    return TopicDeleteResponse.from_domain(result)
