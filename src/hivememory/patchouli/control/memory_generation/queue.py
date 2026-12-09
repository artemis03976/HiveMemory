"""Patchouli 记忆生成的工作队列适配层。"""

from __future__ import annotations

import asyncio
import copy
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Any, cast

from hivememory.components.events.publisher import RuntimeEventPublisher
from hivememory.components.work_queue import (
    FailureAction,
    FailureDecision,
    QueuePolicy,
    QueueTaskIdentity,
    TaskHandle,
    TaskOutcome,
    WorkExecutionContext,
    WorkHandlerPort,
    WorkPayloadCodecRegistry,
    WorkQueueRuntime,
    WorkQueueShutdownSummary,
    adapt_queue_task,
    encode_canonical_json,
)
from hivememory.core.errors import (
    DomainError,
    MemoryMergeAbortedError,
    ModelContextWindowExceededError,
    ModelProviderError,
)
from hivememory.core.models import (
    ActorIdentity,
    LogicalBlock,
    MemoryAtom,
    TopicAssetBinding,
    TopicFold,
    WorkspaceIdentity,
)
from hivememory.engines.generation.models import GenerationRequest
from hivememory.infrastructure.llm.base import ModelUsageTally, tally_model_usage
from hivememory.infrastructure.work_queue import InMemoryWorkStore
from hivememory.patchouli.control.memory_generation.models import (
    InteractionArtifactInput,
    MemoryGenerationResult,
    MemoryGenerationSource,
    MemoryGenerationTaskSpec,
)

logger = logging.getLogger(__name__)

MemoryGenerationResults = tuple[MemoryGenerationResult, ...]
# 第二个参数在数据面开始写入记忆之前调用。
ExecuteGeneration = Callable[
    [MemoryGenerationTaskSpec, Callable[[], None]],
    Awaitable[list[MemoryGenerationResult]],
]


@dataclass(frozen=True)
class _MemoryGenerationWork:
    """控制层送入队列的私有不可变信封。

    ``MemoryGenerationTaskSpec`` 是跨控制面与数据面的业务输入；``task_id``
    只服务队列身份和任务观测，因此二者只在队列边界内组合，不再作为一份
    公开的 Memory Generation 模型。
    """

    task_id: str
    spec: MemoryGenerationTaskSpec

    @property
    def topic_id(self) -> str:
        return self.spec.topic_id

    @property
    def intent_id(self) -> str | None:
        return self.spec.intent_id

    @property
    def pending_alias(self) -> str | None:
        return self.spec.pending_alias


def _require_text(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must not be blank")
    return value


def _require_string(value: object, *, field_name: str) -> str:
    """校验允许为空但不允许改变类型的展示文本。"""
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    return value


def _require_optional_text(value: object, *, field_name: str) -> str | None:
    """校验可选领域 ID；存在时必须是非空字符串。"""
    if value is None:
        return None
    return _require_text(value, field_name=field_name)


def _require_exact_keys(
    payload: dict[object, object],
    *,
    expected: set[str],
    field_name: str,
) -> None:
    """拒绝缺失/额外字段，避免 codec 接受第二份平铺身份投影。"""
    actual = set(payload)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(str(key) for key in actual - expected)
        raise ValueError(f"{field_name} schema mismatch: missing={missing}, extra={extra}")


class _MemoryGenerationWorkAdapter:
    """Memory Generation 私有工作信封 1.7 的队列适配器。

    适配器集中定义工作标识、同 topic 顺序键和幂等键，并负责在每次执行尝试前
    重建独立的领域任务对象。1.3 起生成材料的轮次带轮次标识与段，交互记录的
    事件带响应序号；1.4 起任务带话题是否随这次沉淀退役；1.5 起生成材料的折叠摘要
    叫 ``fold_summary``；1.6 起生成请求中本话题生成的记忆叫 ``topic_generated_memory_ids``；
    1.7 起生成请求带话题的进展记录（``progress_record``：馆长沉淀的目录，主动写入的背景）。
    """

    kind = "patchouli.memory_generation"
    schema_version = "1.7"

    @staticmethod
    def identity(work: _MemoryGenerationWork) -> QueueTaskIdentity:
        """从领域任务中派生稳定的队列标识和调度元数据。

        只有话题的沉淀带顺序键：同一话题的几次沉淀与退役依次执行，后一次执行时才读得到
        前一次新建、记作本话题生成的记忆，读回的保存工作也按保存顺序执行。其余来源不按
        话题排序，同一话题的主动写入照常并行生成。
        """

        settles = work.spec.source == MemoryGenerationSource.SETTLE
        return QueueTaskIdentity(
            work_id=MemoryGenerationQueue.work_id_for(work.task_id),
            ordering_key=work.topic_id if settles else None,
            correlation_id=work.intent_id or work.pending_alias or work.task_id,
            idempotency_key=work.task_id,
        )

    def encode(self, work: _MemoryGenerationWork) -> object:
        """将领域任务编码为可进入通用 payload codec 的 JSON 值。"""

        if not isinstance(work, _MemoryGenerationWork):
            raise TypeError("memory generation payload has an unexpected type")

        spec = work.spec
        _require_text(work.task_id, field_name="task_id")
        _require_text(spec.topic_id, field_name="topic_id")
        _require_text(spec.label, field_name="label")
        _require_optional_text(spec.intent_id, field_name="intent_id")
        _require_optional_text(spec.pending_alias, field_name="pending_alias")
        return {
            "task_id": work.task_id,
            "spec": {
                "belong_to": spec.belong_to.model_dump(mode="json"),
                "from_actor": spec.from_actor.model_dump(mode="json"),
                "topic_id": spec.topic_id,
                "label": spec.label,
                "source": spec.source.value,
                "request": spec.request.model_dump(mode="json"),
                "interaction_input": self._encode_interaction_input(spec.interaction_input),
                "intent_id": spec.intent_id,
                "pending_alias": spec.pending_alias,
                "retires_topic": spec.retires_topic,
            },
        }

    def decode(self, payload: object) -> _MemoryGenerationWork:
        """从 JSON 值重建一次执行尝试专用的领域任务。"""

        if not isinstance(payload, dict):
            raise TypeError("memory generation payload must be an object")
        _require_exact_keys(
            payload,
            expected={"task_id", "spec"},
            field_name="memory generation payload",
        )
        raw_spec = payload.get("spec")
        if not isinstance(raw_spec, dict):
            raise TypeError("memory generation payload.spec must be an object")
        _require_exact_keys(
            raw_spec,
            expected={
                "belong_to",
                "from_actor",
                "topic_id",
                "label",
                "source",
                "request",
                "interaction_input",
                "intent_id",
                "pending_alias",
                "retires_topic",
            },
            field_name="memory generation payload.spec",
        )
        raw_request = raw_spec.get("request")
        raw_scope = raw_spec.get("belong_to")
        raw_actor = raw_spec.get("from_actor")
        retires_topic = raw_spec.get("retires_topic")
        if not isinstance(retires_topic, bool):
            raise TypeError("memory generation payload.spec.retires_topic must be a boolean")
        if not isinstance(raw_request, dict):
            raise TypeError("memory generation payload.spec.request must be an object")
        if not isinstance(raw_scope, dict):
            raise TypeError("memory generation payload.spec.belong_to must be an object")
        if not isinstance(raw_actor, dict):
            raise TypeError("memory generation payload.spec.from_actor must be an object")

        request_data = dict(raw_request)
        existing_memory = request_data.get("existing_memory")
        if existing_memory is not None:
            if not isinstance(existing_memory, dict):
                raise TypeError("request.existing_memory must be an object")
            # GenerationRequest 将 existing_memory 声明为 Any，需要在 codec
            # 边界显式恢复领域类型，避免数据面收到普通 dict。
            request_data["existing_memory"] = MemoryAtom.model_validate(existing_memory)

        work = _MemoryGenerationWork(
            task_id=_require_text(payload.get("task_id"), field_name="task_id"),
            spec=MemoryGenerationTaskSpec(
                belong_to=WorkspaceIdentity.model_validate(raw_scope),
                from_actor=ActorIdentity.model_validate(raw_actor),
                topic_id=_require_text(
                    raw_spec.get("topic_id"),
                    field_name="topic_id",
                ),
                label=_require_text(raw_spec.get("label"), field_name="label"),
                source=MemoryGenerationSource(raw_spec["source"]),
                request=GenerationRequest.model_validate(request_data),
                interaction_input=self._decode_interaction_input(raw_spec.get("interaction_input")),
                intent_id=_require_optional_text(
                    raw_spec.get("intent_id"),
                    field_name="intent_id",
                ),
                pending_alias=_require_optional_text(
                    raw_spec.get("pending_alias"),
                    field_name="pending_alias",
                ),
                retires_topic=retires_topic,
            ),
        )
        # 重新编码并比较整个领域 DTO，拒绝嵌套模型为兼容旧入口而忽略的额外
        # 字段，也拒绝缺字段经默认值补齐后继续执行。
        if self.encode(work) != payload:
            raise ValueError("memory generation payload is not canonical")
        return work

    @staticmethod
    def _encode_interaction_input(
        interaction_input: InteractionArtifactInput | None,
    ) -> object:
        if interaction_input is None:
            return None
        return {
            "topic_id": interaction_input.topic_id,
            "topic_title": interaction_input.topic_title,
            "topic_summary": interaction_input.topic_summary,
            "blocks": [block.model_dump(mode="json") for block in interaction_input.interactions],
            "folds": [fold.model_dump(mode="json") for fold in interaction_input.folds],
            "asset_bindings": [
                binding.model_dump(mode="json") for binding in interaction_input.asset_bindings
            ],
        }

    @staticmethod
    def _decode_interaction_input(payload: object) -> InteractionArtifactInput | None:
        if payload is None:
            return None
        if not isinstance(payload, dict):
            raise TypeError("interaction_input must be an object")
        raw_blocks = payload.get("blocks", [])
        if not isinstance(raw_blocks, list):
            raise TypeError("interaction_input.blocks must be an array")
        raw_folds = payload.get("folds", [])
        if not isinstance(raw_folds, list):
            raise TypeError("interaction_input.folds must be an array")
        raw_bindings = payload.get("asset_bindings", [])
        if not isinstance(raw_bindings, list):
            raise TypeError("interaction_input.asset_bindings must be an array")
        return InteractionArtifactInput(
            topic_id=_require_text(
                payload.get("topic_id"),
                field_name="interaction_input.topic_id",
            ),
            topic_title=_require_string(
                payload.get("topic_title"),
                field_name="interaction_input.topic_title",
            ),
            topic_summary=_require_string(
                payload.get("topic_summary"),
                field_name="interaction_input.topic_summary",
            ),
            interactions=tuple(LogicalBlock.model_validate(block) for block in raw_blocks),
            folds=tuple(TopicFold.model_validate(fold) for fold in raw_folds),
            asset_bindings=tuple(
                TopicAssetBinding.model_validate(binding) for binding in raw_bindings
            ),
        )


class MemoryGenerationHandle(TaskHandle[MemoryGenerationResults]):
    """记忆生成工作被接纳后返回的类型化控制句柄。

    payload bytes 只用于同一 work identity 的进程内冲突检测，不作为任务状态
    或对外工作定义暴露。``model_usage`` 是这项工作执行期间各模型的用量合计，执行中断时
    已经完成的调用也在其中，供控制器发布领域终态。
    """

    def __init__(
        self,
        *,
        payload_bytes: bytes,
        work_id: str,
        queue: WorkQueueRuntime,
    ) -> None:
        super().__init__(work_id=work_id, queue=queue)
        self._payload_bytes = payload_bytes
        self._commit_started = False
        self.model_usage = ModelUsageTally()

    def matches_payload(self, payload_bytes: bytes) -> bool:
        """判断重复 work identity 是否仍指向同一不可变 payload。"""

        return self._payload_bytes == payload_bytes

    @property
    def commit_started(self) -> bool:
        """数据面是否已开始写入记忆；开始之后取消不会中途打断写入。"""

        return self._commit_started

    def _record_commit_started(self) -> None:
        self._commit_started = True


class _SavedWorkV16Adapter(_MemoryGenerationWorkAdapter):
    """只用于读回升级前以 1.6 保存的工作：那时生成请求还不带进展记录。

    补为空的进展记录：写入与更新的背景是保存时构造的上下文，补齐后与保存时相同；沉淀的材料在执行
    时重新准备，不读保存的上下文。其余字段与 1.7 相同，补齐后按 1.7 的规则严格解码。
    """

    schema_version = "1.6"

    def decode(self, payload: object) -> _MemoryGenerationWork:
        upgraded = cast(dict[str, Any], copy.deepcopy(payload))
        upgraded["spec"]["request"]["progress_record"] = []
        return super().decode(upgraded)


class _SavedWorkV15Adapter(_SavedWorkV16Adapter):
    """只用于读回升级前以 1.5 保存的工作：那时生成请求中本话题生成的记忆叫
    ``topic_write_memory_ids``。

    改名为 ``topic_generated_memory_ids``，值不变。其余字段与 1.6 相同，改名后按 1.6 的读回
    规则继续补齐。
    """

    schema_version = "1.5"

    def decode(self, payload: object) -> _MemoryGenerationWork:
        upgraded = cast(dict[str, Any], copy.deepcopy(payload))
        request = upgraded["spec"]["request"]
        request["topic_generated_memory_ids"] = request.pop("topic_write_memory_ids")
        return super().decode(upgraded)


class _SavedWorkV14Adapter(_SavedWorkV15Adapter):
    """只用于读回升级前以 1.4 保存的工作：那时生成材料的折叠摘要叫 ``state_summary``。

    改名为 ``fold_summary``，值不变。其余字段与 1.5 相同，改名后按 1.5 的读回规则继续升级。
    """

    schema_version = "1.4"

    def decode(self, payload: object) -> _MemoryGenerationWork:
        upgraded = cast(dict[str, Any], copy.deepcopy(payload))
        context = upgraded["spec"]["request"]["context"]
        context["fold_summary"] = context.pop("state_summary")
        return super().decode(upgraded)


class _SavedWorkV13Adapter(_SavedWorkV14Adapter):
    """只用于读回升级前以 1.3 保存的工作：那时任务还不带话题是否随沉淀退役。

    那时每次话题的沉淀都结束话题，沉淀任务因此补为退役；
    其余来源补为不退役。其余字段与 1.4 相同，补齐后按 1.4 的读回规则继续升级。
    """

    schema_version = "1.3"

    def decode(self, payload: object) -> _MemoryGenerationWork:
        upgraded = cast(dict[str, Any], copy.deepcopy(payload))
        spec = upgraded["spec"]
        spec["retires_topic"] = spec["source"] == MemoryGenerationSource.SETTLE.value
        return super().decode(upgraded)


class _SavedWorkV12Adapter(_SavedWorkV13Adapter):
    """只用于读回升级前以 1.2 保存的工作：那时生成材料的轮次没有轮次标识与段，交互记录的
    事件没有响应序号。

    补成空的轮次标识、空的段与空的响应序号：材料不印段标签，模型无从引用，工作照常执行，
    生成的版本记录不带引用。其余字段与 1.3 相同，补齐后按 1.3 的读回规则继续补齐；结构不对
    的载荷在这里或严格解码时被拒绝，由读回方写进 rejected 文件。
    """

    schema_version = "1.2"

    def decode(self, payload: object) -> _MemoryGenerationWork:
        upgraded = cast(dict[str, Any], copy.deepcopy(payload))
        spec = upgraded["spec"]
        for turn in spec["request"]["context"]["turns"]:
            turn["turn_id"] = ""
            turn["segments"] = []
        if spec["interaction_input"] is not None:
            for block in spec["interaction_input"]["blocks"]:
                for event in block["turn"]["turn_events"]:
                    event["response_index"] = None
        return super().decode(upgraded)


class _SavedWorkV11Adapter(_SavedWorkV12Adapter):
    """只用于读回升级前以 1.1 保存的工作：那时修订的 ``update_focus`` 还没有 ``base_version``。

    补上任务构建时读到的基础记忆（``existing_memory``）的版本：修订以这一版为底计算，此后基础
    再被修改时照常拒绝写回。其余字段与 1.2 相同，补齐后按 1.2 的读回规则继续补齐。
    """

    schema_version = "1.1"

    def decode(self, payload: object) -> _MemoryGenerationWork:
        upgraded = cast(dict[str, Any], copy.deepcopy(payload))
        request = upgraded["spec"]["request"]
        if request["update_focus"] is not None:
            request["update_focus"]["base_version"] = request["existing_memory"]["meta"]["version"]
        return super().decode(upgraded)


def memory_generation_failure_reason(error: Exception) -> str:
    """把生成数据面抛出的异常映射为稳定原因码，只用于观测与诊断，不驱动重试。

    超窗是提供商失败的子类，必须先于它判断。合并中止的拒绝原因在 ``details``
    中，各抛出点都带 ``reason``；缺少时这里抛错，由运行时按分类器失败收尾。
    """
    if isinstance(error, MemoryMergeAbortedError):
        return f"merge_aborted.{error.details['reason']}"
    if isinstance(error, ModelContextWindowExceededError):
        return "model_context_window_exceeded"
    if isinstance(error, ModelProviderError):
        return "model_provider_failed"
    if isinstance(error, TimeoutError):
        return "memory_generation_timed_out"
    if isinstance(error, DomainError):
        return error.code
    return "memory_generation_failed"


class MemoryGenerationHandler(WorkHandlerPort[_MemoryGenerationWork, str]):
    """将单次队列执行尝试适配到现有的记忆生成数据面。

    handler 只执行生成并分类失败；任务状态仍由通用 runtime 维护，领域结果通过
    对应的类型化 handle 暂存在进程内，供控制器收尾任务的领域终态。
    """

    def __init__(
        self,
        execute_generation: ExecuteGeneration,
        handles: dict[str, MemoryGenerationHandle],
    ) -> None:
        self._execute_generation = execute_generation
        self._handles = handles

    async def execute(
        self,
        work: _MemoryGenerationWork,
        context: WorkExecutionContext,
    ) -> str:
        """执行一次记忆生成尝试，并保存领域结果供 finalize 使用。"""

        handle = self._handles[context.work_id]
        handle._record_execution_started()
        with tally_model_usage(handle.model_usage):
            results = await self._execute_generation(work.spec, handle._record_commit_started)
        if not isinstance(results, list) or not all(
            isinstance(result, MemoryGenerationResult) for result in results
        ):
            raise TypeError("memory generation handler must return MemoryGenerationResult list")
        typed_results = tuple(results)
        handle._record_execution_result(typed_results)
        return context.work_id

    def classify_failure(
        self,
        error: Exception,
        context: WorkExecutionContext,
    ) -> FailureDecision:
        """按异常给出原因码并记录失败，禁止自动重放整条记忆生成数据面。

        这里是持有原始异常的一层，同一次失败只在这里记日志：领域错误记 ``details``，
        提供商失败与超时由原因码说明，其余异常带堆栈。
        """

        handle = self._handles.get(context.work_id)
        if handle is not None:
            handle._record_execution_error(error)
        reason = memory_generation_failure_reason(error)
        expected = isinstance(error, DomainError | ModelProviderError | TimeoutError)
        logger.error(
            "Memory generation failed: work_id=%s, reason=%s, error_class=%s, details=%s",
            context.work_id,
            reason,
            type(error).__name__,
            error.details if isinstance(error, DomainError) else None,
            exc_info=None if expected else error,
        )
        return FailureDecision(action=FailureAction.FAIL, reason=reason)


class MemoryGenerationQueue:
    """Patchouli 的结构化记忆生成队列边界。

    对外由 Controller 交付任务规范和身份，在本模块内包装为私有工作信封后
    转换成 ``WorkItem``；类型化 handle 与执行结果仅服务当前进程，运行时状态
    仍统一来自 ``WorkRecord``。
    """

    LANE = "patchouli.memory_generation"

    def __init__(
        self,
        execute_generation: ExecuteGeneration,
        *,
        store: InMemoryWorkStore | None = None,
        runtime_events: RuntimeEventPublisher | None = None,
        policy: QueuePolicy | None = None,
    ) -> None:
        if policy is not None and policy.max_attempts != 1:
            raise ValueError("memory generation queue requires max_attempts=1")

        self._adapter = _MemoryGenerationWorkAdapter()
        self._codecs = WorkPayloadCodecRegistry()
        self._codecs.register(self._adapter)
        # 升级前保存的工作仍按 1.1～1.6 读回；新工作只以当前版本编码。
        self._codecs.register(_SavedWorkV16Adapter())
        self._codecs.register(_SavedWorkV15Adapter())
        self._codecs.register(_SavedWorkV14Adapter())
        self._codecs.register(_SavedWorkV13Adapter())
        self._codecs.register(_SavedWorkV12Adapter())
        self._codecs.register(_SavedWorkV11Adapter())
        self._handles: dict[str, MemoryGenerationHandle] = {}
        self._handler = MemoryGenerationHandler(
            execute_generation,
            self._handles,
        )
        self._runtime = WorkQueueRuntime(
            store=store or InMemoryWorkStore(),
            payload_codecs=self._codecs,
            runtime_events=runtime_events,
            worker_poll_interval_seconds=0.02,
            shutdown_wait_seconds=2.0,
        )
        policy = policy or QueuePolicy(
            capacity=128,
            max_concurrency=2,
            timeout_seconds=300.0,
            max_attempts=1,
            terminal_retention=100,
        )
        # 同一话题的沉淀必须依次执行（见 identity），这不是可调的配置项。
        self._lane = self._runtime.register_lane(
            self.LANE,
            handler=self._handler,
            policy=replace(policy, ordered_by_key=True),
        )
        self._start_lock = asyncio.Lock()

    @property
    def runtime(self) -> WorkQueueRuntime:
        return self._runtime

    @property
    def terminal_retention(self) -> int:
        return self._lane.policy.terminal_retention

    @property
    def started(self) -> bool:
        return self._runtime.started

    async def start(self) -> None:
        """幂等启动底层工作队列运行时。"""

        async with self._start_lock:
            if not self._runtime.started:
                await self._runtime.start()

    async def stop_dispatch(self) -> None:
        """停止取新工作；已在执行的工作照常结束，入队照常接受。"""

        await self._runtime.stop_dispatch()

    async def stop(self) -> WorkQueueShutdownSummary:
        """停止底层运行时并返回尚未完成的工作摘要。"""

        return await self._runtime.stop()

    def encode_for_restart(self, task_id: str, spec: MemoryGenerationTaskSpec) -> dict[str, object]:
        """把一项未执行的工作编码为保存文件中的一项，载荷与入队时的工作信封相同。"""

        return {
            "kind": self._adapter.kind,
            "schema_version": self._adapter.schema_version,
            "payload": self._adapter.encode(_MemoryGenerationWork(task_id=task_id, spec=spec)),
        }

    def decode_for_restart(self, item: object) -> MemoryGenerationTaskSpec:
        """解码保存文件中的一项；``kind`` 或版本不认识、载荷不规范时抛错。"""

        if not isinstance(item, dict):
            raise TypeError("saved memory generation work must be an object")
        _require_exact_keys(
            item,
            expected={"kind", "schema_version", "payload"},
            field_name="saved memory generation work",
        )
        kind = item["kind"]
        schema_version = item["schema_version"]
        if not isinstance(kind, str) or not isinstance(schema_version, int | str):
            raise TypeError("saved memory generation work has an invalid kind or schema_version")
        work = self._codecs.decode(kind, schema_version, encode_canonical_json(item["payload"]))
        if not isinstance(work, _MemoryGenerationWork):
            raise TypeError("saved work is not memory generation work")
        return work.spec

    async def submit(
        self,
        task_id: str,
        spec: MemoryGenerationTaskSpec,
    ) -> MemoryGenerationHandle:
        """接纳一个领域工作定义并返回类型化控制句柄。"""

        work = _MemoryGenerationWork(task_id=task_id, spec=spec)
        item = adapt_queue_task(
            work,
            lane=self.LANE,
            adapter=self._adapter,
            codecs=self._codecs,
        )
        existing = self._handles.get(item.work_id)
        if existing is not None:
            if not existing.matches_payload(item.payload):
                raise ValueError(
                    f"memory generation work already exists with different payload: {item.work_id}"
                )
            return existing
        handle = MemoryGenerationHandle(
            payload_bytes=item.payload,
            work_id=item.work_id,
            queue=self._runtime,
        )
        # worker 可能在 enqueue 返回前取得工作，必须先注册 handle，确保 handler
        # 总能找到用于记录进程内结果的目标。
        self._handles[item.work_id] = handle
        try:
            await self._runtime.enqueue(item)
        except BaseException:
            self._handles.pop(item.work_id, None)
            raise
        return handle

    def release(self, handle: MemoryGenerationHandle) -> None:
        """保留任务被淘汰后，释放其进程内类型化结果数据。"""

        self._handles.pop(handle.work_id, None)

    async def get(self, work_id: str):
        """读取底层 ``WorkRecord`` 快照。"""

        return await self._runtime.get(work_id)

    async def wait(self, work_id: str, timeout: float | None = None):
        """等待底层工作进入终态。"""

        return await self._runtime.wait(work_id, timeout=timeout)

    async def cancel(
        self,
        work_id: str,
        *,
        reason: str = "user_requested",
    ) -> bool:
        """向底层运行时请求取消指定工作。"""

        return await self._runtime.cancel(work_id, reason=reason)

    @staticmethod
    def work_id_for(task_id: str) -> str:
        """生成记忆任务在通用运行时中的稳定工作标识。"""

        return f"memory_generation:{task_id}"


__all__ = [
    "MemoryGenerationHandle",
    "MemoryGenerationHandler",
    "MemoryGenerationQueue",
    "MemoryGenerationResults",
    "TaskOutcome",
    "memory_generation_failure_reason",
]
