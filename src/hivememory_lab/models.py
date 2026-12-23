"""按开发 checkout 的配置解析模型，供评测使用。

凭证与后端一样来自环境变量和 ``.env``；模型清单取开发 checkout 的 ``configs/models.yaml``。
"""

from __future__ import annotations

from hivememory.config.app import (
    load_default_config,
    provider_credentials_from_env,
)
from hivememory.core.models.model_definition import ModelSelection
from hivememory.infrastructure.llm.base import LLMRequestParams
from hivememory.system.model_registry import ModelRegistry
from hivememory.system.provider_registry import ProviderRegistry


def model_params(selection: ModelSelection) -> LLMRequestParams:
    """按模型选择解析请求参数。"""
    providers = ProviderRegistry(env_providers=provider_credentials_from_env())
    return ModelRegistry(provider_registry=providers).resolve(selection)


def default_generation_model() -> str:
    """主配置中记忆整理模型的标识：评测没有指定生成模型时，试验实例用它生成记忆。"""
    llm = load_default_config().patchouli.llm
    if llm is None or llm.model_id is None:
        raise SystemExit("主配置的 patchouli.llm 没有写模型；用 --generation-model 指定生成模型")
    return llm.model_id
