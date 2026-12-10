"""按开发 checkout 的配置解析模型：评测的判官与回放的记忆整理模型共用。

凭证与后端一样来自环境变量和 ``.env``；模型清单取开发 checkout 的 ``configs/models.yaml``。
"""

from __future__ import annotations

from hivememory.config.app import (
    load_app_config,
    load_default_config,
    provider_credentials_from_env,
)
from hivememory.config.patchouli import ExtractorConfig
from hivememory.core.models.model_definition import ModelSelection
from hivememory.infrastructure.llm.base import BaseLLMService, LLMRequestParams
from hivememory.infrastructure.llm.litellm_service import LiteLLMService
from hivememory.system.model_registry import ModelRegistry
from hivememory.system.provider_registry import ProviderRegistry


def model_params(selection: ModelSelection) -> LLMRequestParams:
    """按模型选择解析请求参数。"""
    providers = ProviderRegistry(env_providers=provider_credentials_from_env())
    return ModelRegistry(provider_registry=providers).resolve(selection)


def resolve_model(selection: ModelSelection) -> tuple[BaseLLMService, LLMRequestParams]:
    """按一个组件的模型配置组装模型服务与请求参数。"""
    return LiteLLMService(), model_params(selection)


def default_generation_model() -> str:
    """主配置中记忆整理模型的标识：评测没有指定生成模型时，试验实例用它生成记忆。"""
    llm = load_default_config().patchouli.llm
    if llm is None or llm.model_id is None:
        raise SystemExit("主配置的 patchouli.llm 没有写模型；用 --generation-model 指定生成模型")
    return llm.model_id


def librarian_model() -> tuple[BaseLLMService, LLMRequestParams, ExtractorConfig]:
    """按日常记忆整理的配置组装模型；返回服务、请求参数与提取器配置。"""
    config = load_app_config()
    if config.patchouli.llm is None:
        raise SystemExit("主配置没有 patchouli.llm，回放需要一个记忆整理模型")
    llm, params = resolve_model(config.patchouli.llm)
    return llm, params, config.patchouli.generation.extractor
