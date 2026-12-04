"""只负责话题选择的 Gateway Engine 原语。"""

from __future__ import annotations

import html
from collections.abc import Sequence

from hivememory.config.gateway import TopicRouterConfig
from hivememory.core.errors import ModelProviderError
from hivememory.core.models import TopicSnapshot, topic_excerpt
from hivememory.core.protocol.gateway import GatewaySessionTurn
from hivememory.engines.gateway.llm import json_analysis_params
from hivememory.engines.gateway.models import TopicRoutingResult
from hivememory.i18n import resolve_language
from hivememory.infrastructure.llm.base import BaseLLMService, LLMRequestParams
from hivememory.prompts.gateway import (
    get_topic_router_system_prompt,
    render_session_turns,
    render_turn_body,
)
from hivememory.utils.json_parser import JSONParseError, parse_llm_json


class TopicRouterError(RuntimeError):
    """Topic Router 的预期能力或解析失败。"""


class TopicRouterEngine:
    """基于 LLM 的独立话题路由能力。"""

    def __init__(
        self,
        *,
        config: TopicRouterConfig,
        llm_service: BaseLLMService | None,
        llm_params: LLMRequestParams | None,
    ) -> None:
        """``llm_params`` 来自 Gateway 的组件 LLM 配置，缺少服务或参数时能力不可用。"""
        self._config = config
        self._llm_service = llm_service
        self._llm_params = json_analysis_params(llm_params)
        self._language = resolve_language().value

    async def route(
        self,
        message: str,
        *,
        topic_snapshots: Sequence[TopicSnapshot],
        session_turns: tuple[GatewaySessionTurn, ...] = (),
    ) -> TopicRoutingResult:
        """选择已有话题或 NEW_TOPIC，不派生其他 Gateway 决策。"""

        if not self._config.enabled:
            return TopicRoutingResult(reason="Topic Router 已禁用")
        if self._llm_service is None or self._llm_params is None:
            raise TopicRouterError("Topic Router 未配置 LLM 服务")

        prompt = get_topic_router_system_prompt(
            language=self._language,
            active_topics_menu=self._render_topics(topic_snapshots),
            session_context=render_session_turns(session_turns),
        )
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": message},
        ]
        try:
            completion = await self._llm_service.complete(messages, self._llm_params)
        except ModelProviderError as exc:
            raise TopicRouterError("Topic Router 提供商调用失败") from exc
        content = completion.text

        # 只转换模型文本解析失败；投影中的程序缺陷继续向上传播。
        try:
            payload = parse_llm_json(content)
        except JSONParseError as exc:
            raise TopicRouterError("Topic Router 返回无效 JSON") from exc
        return self._validate_result(payload, topic_snapshots)

    @staticmethod
    def _render_topics(topic_snapshots: Sequence[TopicSnapshot]) -> str:
        """候选话题渲染为 ``<topic>`` 元素：标识与标题在属性里，子元素是话题摘要、最近一条进展记录
        的节选（写过进展记录时）与最后一轮的节选（收到过交互时），正文与属性都转义。

        最后一轮补上菜单缺的“话题眼下在做什么”：标题与摘要只在命名时写一次，进展记录又滞后于
        最近几轮。本会话上一轮所在话题的最后一轮通常就是会话最近轮次中的最后一轮，模型由此认出它。
        """
        if not topic_snapshots:
            return ""
        lines: list[str] = []
        for snapshot in topic_snapshots:
            lines.append(
                f'<topic id="{html.escape(snapshot.topic_id)}" '
                f'title="{html.escape(snapshot.topic_title)}">'
            )
            lines.append(f"<summary>{html.escape(snapshot.topic_summary, quote=False)}</summary>")
            if snapshot.progress_record:
                progress = topic_excerpt(snapshot.progress_record[-1].text)
                lines.append(
                    f"<latest_progress>{html.escape(progress, quote=False)}</latest_progress>"
                )
            last_turn = snapshot.last_turn_excerpt
            if last_turn is not None:
                lines.append("<last_turn>")
                lines.append(render_turn_body(last_turn.user, last_turn.assistant))
                lines.append("</last_turn>")
            lines.append("</topic>")
        return "\n".join(lines)

    @staticmethod
    def _validate_result(
        payload: object,
        topic_snapshots: Sequence[TopicSnapshot],
    ) -> TopicRoutingResult:
        """只读 ``target_topic`` 与 ``reason``，模型多给的字段忽略。"""
        if not isinstance(payload, dict):
            raise TopicRouterError("Topic Router 未返回 JSON object")
        topic_id = payload.get("target_topic")
        if not isinstance(topic_id, str) or not topic_id:
            raise TopicRouterError("Topic Router 缺少 target_topic")
        allowed_ids = {snapshot.topic_id for snapshot in topic_snapshots}
        if topic_id != "NEW_TOPIC" and topic_id not in allowed_ids:
            raise TopicRouterError("Topic Router 返回了候选列表之外的话题")
        return TopicRoutingResult(topic_id=topic_id, reason=str(payload.get("reason") or ""))


__all__ = ["TopicRouterEngine", "TopicRouterError"]
