"""共享查询分析 Engine 原语，属于 Resolver 的私有实现。

一次 LLM 调用同时完成意图识别、指代消解与查询重写、检索关键词提取，
复合意图时再给出子意图列表。
"""

from __future__ import annotations

from hivememory.config.gateway import UserQueryAnalysisConfig
from hivememory.core.errors import ModelProviderError
from hivememory.core.models import (
    TURN_TEXT_MAX_CHARS,
    TopicRecentInteractions,
    final_assistant_message,
    truncate_text,
)
from hivememory.core.protocol.gateway import GatewaySessionTurn, IntentType
from hivememory.engines.gateway.llm import json_analysis_params
from hivememory.engines.gateway.models import QueryUnderstandingResult
from hivememory.i18n import resolve_language
from hivememory.infrastructure.llm.base import BaseLLMService, LLMRequestParams
from hivememory.prompts.gateway import (
    get_query_understanding_system_prompt,
    render_session_turns,
    render_topic_element,
    render_turn_body,
)
from hivememory.utils.json_parser import JSONParseError, parse_llm_json


class QueryUnderstandingError(RuntimeError):
    """Query Understanding 的预期能力或解析失败。"""


class QueryUnderstandingEngine:
    """基于单次 LLM 调用的共享查询分析能力。"""

    def __init__(
        self,
        *,
        config: UserQueryAnalysisConfig,
        llm_service: BaseLLMService | None,
        llm_params: LLMRequestParams | None,
    ) -> None:
        """``llm_params`` 来自 Gateway 的组件 LLM 配置，缺少服务或参数时能力不可用。"""
        self._config = config
        self._llm_service = llm_service
        self._llm_params = json_analysis_params(llm_params)
        self._language = resolve_language().value

    async def analyze(
        self,
        message: str,
        *,
        topic_data: TopicRecentInteractions | None = None,
        session_turns: tuple[GatewaySessionTurn, ...] = (),
    ) -> QueryUnderstandingResult:
        """完成一次共享查询分析，不执行检索、写入或话题选择。"""

        if self._llm_service is None or self._llm_params is None:
            raise QueryUnderstandingError("Query Understanding 未配置 LLM 服务")

        prompt = get_query_understanding_system_prompt(
            language=self._language,
            topic_context=self._render_topic_context(topic_data),
            session_context=render_session_turns(
                session_turns,
                latest_chars=TURN_TEXT_MAX_CHARS,
                earlier_chars=TURN_TEXT_MAX_CHARS,
            ),
        )
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": message},
        ]
        try:
            completion = await self._llm_service.complete(messages, self._llm_params)
        except ModelProviderError as exc:
            raise QueryUnderstandingError("Query Understanding 提供商调用失败") from exc
        content = completion.text

        # 只转换模型文本解析失败；投影中的程序缺陷继续向上传播。
        try:
            payload = parse_llm_json(content)
        except JSONParseError as exc:
            raise QueryUnderstandingError("Query Understanding 返回无效 JSON") from exc
        return self._validate_result(payload)

    def _render_topic_context(self, topic: TopicRecentInteractions | None) -> str:
        """话题背景渲染为 ``<topic>`` 元素，写法与话题路由的候选话题相同：话题时间线上最近几轮的正文
        按同一上限从开头截，在 ``<recent_turns>`` 中按先后编号。

        每一轮的回复只取最后一条助手消息；没有用户消息的一轮（例如后台唤醒）用户消息为空。
        """
        if topic is None:
            return ""
        text_limit = self._config.context_text_limit
        recent = topic.interactions[-self._config.context_block_limit :]
        turns = None
        if recent and self._config.context_block_limit > 0:
            elements = []
            for index, placed in enumerate(recent, 1):
                events = placed.interaction.turn_events
                user = next((event.content for event in events if event.kind == "user_message"), "")
                elements.append(
                    f'<turn n="{index}">\n'
                    + render_turn_body(
                        truncate_text(user, text_limit),
                        truncate_text(final_assistant_message(events), text_limit),
                    )
                    + "\n</turn>"
                )
            turns = "<recent_turns>\n" + "\n".join(elements) + "\n</recent_turns>"
        return render_topic_element(
            "topic",
            topic_id=topic.topic.topic_id,
            title=topic.topic.topic_title,
            summary=topic.topic.topic_summary,
            latest_progress=None,
            turns=turns,
        )

    @staticmethod
    def _validate_result(payload: object) -> QueryUnderstandingResult:
        if not isinstance(payload, dict):
            raise QueryUnderstandingError("Query Understanding 未返回 JSON object")
        rewritten_query = payload.get("rewritten_query")
        if not isinstance(rewritten_query, str) or not rewritten_query.strip():
            raise QueryUnderstandingError("Query Understanding 缺少 rewritten_query")

        intent_raw = payload.get("intent_type")
        try:
            intent_type = IntentType(str(intent_raw))
        except ValueError:
            intent_type = IntentType.RAG

        keywords_raw = payload.get("search_keywords")
        search_keywords = (
            tuple(str(kw) for kw in keywords_raw if str(kw).strip())
            if isinstance(keywords_raw, list)
            else ()
        )

        sub_intents_raw = payload.get("sub_intents")
        sub_intents = (
            tuple(str(item) for item in sub_intents_raw if str(item).strip())
            if isinstance(sub_intents_raw, list)
            else ()
        )

        return QueryUnderstandingResult(
            intent_type=intent_type,
            rewritten_query=rewritten_query,
            search_keywords=search_keywords,
            sub_intents=sub_intents,
            reason=str(payload.get("reason") or ""),
        )


__all__ = ["QueryUnderstandingEngine", "QueryUnderstandingError"]
