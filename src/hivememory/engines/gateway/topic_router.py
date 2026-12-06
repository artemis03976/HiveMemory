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
    get_topic_router_user_prompt,
    render_current_input,
    render_session_turns,
    render_turn_body,
)
from hivememory.utils.json_parser import JSONParseError, parse_llm_json

# 路由读到的会话最近几轮中，最近一轮与更早轮次的用户消息、回复各截到这么多字符。会话块每轮都变、
# 命不中前缀缓存，是路由输入中最长的部分；判断延续只需要每轮的开头。
SESSION_LATEST_TURN_CHARS = 300
SESSION_EARLIER_TURN_CHARS = 150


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
            return TopicRoutingResult()
        if self._llm_service is None or self._llm_params is None:
            raise TopicRouterError("Topic Router 未配置 LLM 服务")

        messages = [
            {"role": "system", "content": get_topic_router_system_prompt(self._language)},
            {
                "role": "user",
                "content": self._user_prompt(message, topic_snapshots, session_turns),
            },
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
        return TopicRoutingResult(
            topic_id=self._validate_result(payload, topic_snapshots), usage=completion.usage
        )

    def _user_prompt(
        self,
        message: str,
        topic_snapshots: Sequence[TopicSnapshot],
        session_turns: tuple[GatewaySessionTurn, ...],
    ) -> str:
        """user 消息：本会话上一轮所在的话题在候选中时单列，其余候选按话题标识排序。

        候选按最近写入的先后交来，一个话题收到新的一轮就换到最前；按标识排序后，菜单只在话题进出
        话题池或内容变化时才变，前缀缓存能命中更长的一段。上一轮所在的话题取会话最近一轮记下的
        话题，与路由失败时续接上一轮的判定相同。
        """
        previous_id = session_turns[-1].topic_id if session_turns else None
        previous = next(
            (snapshot for snapshot in topic_snapshots if snapshot.topic_id == previous_id), None
        )
        others = sorted(
            (snapshot for snapshot in topic_snapshots if snapshot is not previous),
            key=lambda snapshot: snapshot.topic_id,
        )
        return get_topic_router_user_prompt(
            self._language,
            other_topics_menu="\n".join(self._render_topic(s, "topic") for s in others),
            session_prev_topic=(
                self._render_topic(previous, "session_prev_topic") if previous is not None else None
            ),
            session_context=render_session_turns(
                session_turns,
                latest_chars=SESSION_LATEST_TURN_CHARS,
                earlier_chars=SESSION_EARLIER_TURN_CHARS,
            ),
            current_input=render_current_input(message, self._language),
        )

    @staticmethod
    def _render_topic(snapshot: TopicSnapshot, tag: str) -> str:
        """一个候选话题渲染为 ``tag`` 元素：标识与标题在属性里，子元素是话题摘要、最近一条进展记录
        的节选（写过进展记录时）与最后一轮的节选（收到过交互时），正文与属性都转义。

        最后一轮说明话题眼下在做什么：标题与摘要只在命名时写一次，进展记录又落后于最近几轮。
        """
        lines = [
            f'<{tag} id="{html.escape(snapshot.topic_id)}" '
            f'title="{html.escape(snapshot.topic_title)}">',
            f"<summary>{html.escape(snapshot.topic_summary, quote=False)}</summary>",
        ]
        if snapshot.progress_record:
            progress = topic_excerpt(snapshot.progress_record[-1].text)
            lines.append(f"<latest_progress>{html.escape(progress, quote=False)}</latest_progress>")
        last_turn = snapshot.last_turn_excerpt
        if last_turn is not None:
            lines.append("<last_turn>")
            lines.append(render_turn_body(last_turn.user, last_turn.assistant))
            lines.append("</last_turn>")
        lines.append(f"</{tag}>")
        return "\n".join(lines)

    @staticmethod
    def _validate_result(
        payload: object,
        topic_snapshots: Sequence[TopicSnapshot],
    ) -> str:
        """校验并返回选中的话题标识。只读 ``target_topic``：模型先写的 ``intent`` 只是让它先写出
        判断，与多给的字段一样不读取。"""
        if not isinstance(payload, dict):
            raise TopicRouterError("Topic Router 未返回 JSON object")
        topic_id = payload.get("target_topic")
        if not isinstance(topic_id, str) or not topic_id:
            raise TopicRouterError("Topic Router 缺少 target_topic")
        allowed_ids = {snapshot.topic_id for snapshot in topic_snapshots}
        if topic_id != "NEW_TOPIC" and topic_id not in allowed_ids:
            raise TopicRouterError("Topic Router 返回了候选列表之外的话题")
        return topic_id


__all__ = ["TopicRouterEngine", "TopicRouterError"]
