"""中立提示词编译的人格、环境通知、空段，以及跟随语言设置。"""

import pytest

from hivememory.core.models import AgentProfile
from hivememory.i18n import Language, set_language
from hivememory.prompts.compilation import compile_prompt_input


@pytest.mark.parametrize(
    "language,expected",
    [
        (
            "zh",
            "[系统通知] 记忆存储当前离线。检索、读取与写入记忆的操作将失败，已知的话题仍可以读取。"
            "请使用已有上下文继续对话。\n\n### 角色设定 ###\n\nPERSONA",
        ),
        (
            "en",
            "[SYSTEM NOTICE] Memory storage is currently OFFLINE. "
            "Searching, reading and writing memories will fail; known topics can still be read. "
            "Continue using the available context.\n\n### PERSONA ###\n\nPERSONA",
        ),
    ],
)
def test_offline_notice_precedes_persona_without_cpu_configuration(language, expected):
    """离线通知不依赖工具开关，先于人格且不承诺执行者的工具能力；文字跟随语言设置。"""
    set_language(Language(language))
    compiled = compile_prompt_input(
        agent_profile=AgentProfile(persona="PERSONA"),
        agent_menu_items=(),
        storage_available=False,
        memory_context="",
        attachment_context="",
    )
    assert compiled.instructions == expected
    assert compiled.language == language


def test_online_empty_persona_and_materials_produce_empty_blocks():
    """在线且没有人格或材料时，不添加空标题、占位内容或连接符。"""
    compiled = compile_prompt_input(
        agent_profile=AgentProfile(persona=""),
        agent_menu_items=(),
        storage_available=True,
        memory_context="",
        attachment_context="",
    )
    assert (compiled.instructions, compiled.turn_context) == ("", "")


@pytest.mark.parametrize("language", ["zh", "en"])
def test_agent_menu_follows_persona_and_names_capability_only(language):
    """可用 agent 列表常驻在人格之后，委托提示只写能力，不写任何协议的指令或动词。"""
    set_language(Language(language))
    compiled = compile_prompt_input(
        agent_profile=AgentProfile(persona="PERSONA"),
        agent_menu_items=("ITEM_A", "ITEM_B"),
        storage_available=True,
        memory_context="",
        attachment_context="",
    )

    persona, header, items, guidance = compiled.instructions.split("\n\n")[1:]
    assert persona == "PERSONA"
    assert header in ("### 可用子代理 ###", "### AVAILABLE SUB-AGENTS ###")
    assert items == "ITEM_A\nITEM_B"
    assert "CALL" not in guidance
