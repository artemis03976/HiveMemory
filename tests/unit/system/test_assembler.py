"""组合根的装配：进程默认语言，共享 LLM 服务与 Gateway、Patchouli 的模型解析，以及插件代为安装的开关。"""

from types import SimpleNamespace

import pytest

from hivememory.config.app import HiveMemoryConfig
from hivememory.config.patchouli import PatchouliConfig, QdrantConfig
from hivememory.core.errors import ModelNotFoundError
from hivememory.core.models.model_definition import ModelSelection
from hivememory.i18n import get_language, set_language
from hivememory.system.assembler import SystemAssembler
from tests.helpers.mid_term_index import install_index_fakes


def test_assemble_sets_process_language_from_runtime_config():
    set_language("zh")
    config = HiveMemoryConfig(runtime_events={"enabled": False}, i18n={"language": "en"})

    SystemAssembler(config).assemble()

    assert get_language() == "en"


def test_gateway_gets_request_params_from_its_own_config():
    """Gateway 的生成参数来自 ``gateway.llm``，覆盖模型默认值，不受 ``patchouli.llm`` 影响。"""
    config = HiveMemoryConfig(runtime_events={"enabled": False})
    config.gateway.llm = ModelSelection(model_id="deepseek-chat", temperature=0.0, max_tokens=512)
    config.patchouli.llm = ModelSelection(
        model_id="deepseek-chat", temperature=0.3, max_tokens=8192
    )
    assembler = SystemAssembler(config)

    llm = assembler._build_llm(assembler._build_registries())

    assert llm.gateway_params is not None
    assert (llm.gateway_params.temperature, llm.gateway_params.max_tokens) == (0.0, 512)


def test_unknown_gateway_model_fails_the_assembly():
    """Gateway 在装配时就要用到模型，清单外的模型名直接报错，不当成没有配置模型。"""
    config = HiveMemoryConfig(runtime_events={"enabled": False})
    config.gateway.llm = ModelSelection(model_id="not-in-the-registry")

    with pytest.raises(ModelNotFoundError, match="not-in-the-registry"):
        SystemAssembler(config).assemble()


def test_registry_credentials_reach_request_params_without_changing_the_config(monkeypatch):
    """注册表补齐的提供商密钥只进入组件的请求参数，配置对象仍是配置文件的内容。

    主配置接口读写的就是这份配置对象：写回请求参数会让密钥进入 config.yaml。
    """
    monkeypatch.setenv("HIVEMEMORY__PROVIDERS__DEEPSEEK__API_KEY", "sk-provider-from-env")
    config = HiveMemoryConfig(runtime_events={"enabled": False})
    config.gateway.llm = ModelSelection(model_id="deepseek-chat", max_tokens=512)
    assembler = SystemAssembler(config)

    llm = assembler._build_llm(assembler._build_registries())

    assert llm.gateway_params is not None
    assert llm.gateway_params.api_key == "sk-provider-from-env"
    assert config.gateway.llm == ModelSelection(model_id="deepseek-chat", max_tokens=512)


def test_gateway_without_model_gets_no_request_params():
    """``gateway.llm`` 为 None 时不取得请求参数，由 Gateway 按无 LLM 降级而不是装配失败。"""
    config = HiveMemoryConfig(runtime_events={"enabled": False})
    config.gateway.llm = None
    assembler = SystemAssembler(config)

    llm = assembler._build_llm(assembler._build_registries())

    assert llm.gateway_params is None


@pytest.mark.asyncio
async def test_host_starts_without_resolving_the_patchouli_configuration():
    """配置里写着清单外的模型和连不上的存储，也不影响完整宿主启停：没有选用写作与检索索引，就不读取它们。"""
    config = HiveMemoryConfig(
        runtime_events={"enabled": False},
        patchouli=PatchouliConfig(
            llm=ModelSelection(model_id="not-in-the-registry"),
            storage=QdrantConfig(host="storage.invalid", port=1),
        ),
    )
    system = SystemAssembler(config).assemble()

    await system.start()
    try:
        health = await system.health()
    finally:
        await system.stop()

    assert health["status"] == "ok"
    assert health["subsystems"]["patchouli"] == {"status": "empty"}


@pytest.mark.asyncio
async def test_host_hands_the_shared_embedding_configuration_to_a_selected_index(
    tmp_path, monkeypatch
):
    """宿主与独立实例用同一份配置：选了中期检索索引时，宿主补上共享的嵌入配置，开馆即盘点。"""
    qdrant, _ = install_index_fakes(monkeypatch)
    config = HiveMemoryConfig(
        runtime_events={"enabled": False},
        patchouli=PatchouliConfig.model_validate(
            {
                "mid_term": {"enabled": True, "index_enabled": True},
                "storage": {"collection_name": "test_memories"},
                "memory_library": {"mid_term": {"db_path": str(tmp_path / "memories.db")}},
            }
        ),
    )
    system = SystemAssembler(config).assemble()

    await system.start()
    try:
        health = await system.health()
    finally:
        await system.stop()

    assert health["subsystems"]["patchouli"] == {"status": "ok"}
    assert await qdrant.client.collection_exists("test_memories")
    await qdrant.client.close()


def test_a_selected_writer_with_an_unknown_model_fails_the_host_assembly():
    """选用写作时，宿主交给 Patchouli 的注册表解析配置的模型：清单外的模型名在装配时报错。"""
    config = HiveMemoryConfig(
        runtime_events={"enabled": False},
        patchouli={
            "llm": {"model_id": "not-in-the-registry"},
            "topics": {"enabled": True},
            "short_term": {"enabled": True, "generation_enabled": True},
        },
    )

    with pytest.raises(ModelNotFoundError, match="not-in-the-registry"):
        SystemAssembler(config).assemble()


@pytest.mark.parametrize("enabled", [True, False])
def test_plugin_installation_follows_the_switch(monkeypatch, enabled):
    """只有打开开关时插件服务才能代为安装：开发实例代为安装会改写日常实例的 harness 绑定与凭据。"""
    # 只替换组合根模块中的 sys：改全局的 sys.platform 会让 shutil.which 在 Linux 上走 Windows 分支。
    monkeypatch.setattr("hivememory.system.assembler.sys", SimpleNamespace(platform="win32"))
    config = HiveMemoryConfig(
        runtime_events={"enabled": False}, system={"plugin_installation_enabled": enabled}
    )

    system = SystemAssembler(config).assemble()

    assert {status.available for status in system.plugin_service.statuses()} == {enabled}
