"""Patchouli 交互提交 application API（公开路由 ``patchouli.public.interaction.submit``）。

一轮已经封口的交互经本地路由交给话题：这一轮已有归属就沿用，否则按调用方给出的目标首次确认，再由
时间线按交互标识追加或核对重交。提交方直接等待这一次接收的结果，Patchouli 不另存提交进度，也不自动
重试：时间线本身记着这一轮是否已经收下，重发以同一交互标识核对即可。

交互提交是系统级操作，不属于 actor 操作：本层只接收授权点以 root 授权组装的 ``IdentityScope`` 作为
归属，只访问这个 Workspace 的话题；交互的参与者在交互本身之中。
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from hivememory.core.errors import ResourceUnavailableError, StorageReadError, StorageWriteError
from hivememory.core.models import IdentityScope, Interaction, require_identity_scope
from hivememory.patchouli.contracts.errors import (
    InteractionAdmissionUnavailableError,
    InteractionApplyUnavailableError,
)
from hivememory.patchouli.contracts.interaction_submission import (
    InteractionOrigin,
    InteractionSubmitResult,
)
from hivememory.patchouli.contracts.local_routes import PatchouliLocalRoutes

if TYPE_CHECKING:
    from hivememory.patchouli.runtime.bus import PatchouliBus

logger = logging.getLogger(__name__)


class InteractionSubmissionService:
    """经本地路由把一轮交互交给话题，并等待它写成。"""

    def __init__(self, *, bus: PatchouliBus) -> None:
        self._bus = bus

    async def submit_interaction(
        self,
        *,
        identity_scope: IdentityScope,
        interaction: Interaction,
        target_topic_id: str | None,
        origin: InteractionOrigin,
        timeout_seconds: float | None = None,
    ) -> InteractionSubmitResult:
        """交出一轮交互并等待它写成，返回实际所在的话题与这次是否新增。

        ``target_topic_id`` 是这一轮还没有归属时的首次确认目标：已有话题的标识或 ``NEW_TOPIC``；
        这一轮已有归属时沿用它，两次请求即使给了不同目标，也以先确认的归属为准。
        ``timeout_seconds`` 从交给话题线程时起算，为空时等到结束。

        - 没有交给话题线程（未完成的操作已达上限，或正在停止接收）时以
          ``InteractionAdmissionUnavailableError`` 拒绝；
        - 等待到期，或话题存储读写失败、结果不明时以 ``InteractionApplyUnavailableError`` 交回，
          交出的操作照常执行到底；
        - 同一标识对应不同的交互时 ``TopicConflictError``、目标话题不存在时
          ``ResourceNotFoundError`` 原样传出。

        都可以用同一交互标识与同一交互重发。``origin`` 只用于观测。
        """
        scope = require_identity_scope(identity_scope)
        try:
            result = await asyncio.wait_for(
                self._bus.request(
                    PatchouliLocalRoutes.TOPIC_RECEIVE_INTERACTION,
                    interaction,
                    target_topic_id,
                    belong_to=scope.workspace_identity,
                ),
                timeout_seconds,
            )
        except ResourceUnavailableError as error:
            if error.details.get("resource") == "topic_thread":
                raise InteractionAdmissionUnavailableError(
                    reason=error.details["reason"]
                ) from error
            raise self._storage_unavailable(interaction, origin, error) from error
        except TimeoutError as error:
            raise InteractionApplyUnavailableError(reason="wait_timeout") from error
        except (StorageReadError, StorageWriteError, OSError) as error:
            raise self._storage_unavailable(interaction, origin, error) from error

        logger.debug(
            "交互已交给话题: interaction_id=%s, topic_id=%s, appended=%s, origin=%s",
            result.interaction_id,
            result.topic_id,
            result.appended,
            origin,
        )
        return result

    @staticmethod
    def _storage_unavailable(
        interaction: Interaction, origin: InteractionOrigin, error: Exception
    ) -> InteractionApplyUnavailableError:
        logger.warning(
            "话题存储没能确认这一轮写成: reason=topic_storage_unavailable, interaction_id=%s, "
            "origin=%s, error_class=%s",
            interaction.interaction_id,
            origin,
            type(error).__name__,
        )
        return InteractionApplyUnavailableError(
            reason="storage_unavailable", error_class=type(error).__name__
        )


__all__ = ["InteractionSubmissionService"]
