"""MCP 入口的文字：服务说明、工具与参数描述、结果文本。

这些文字进入外部 Agent 的上下文，描述检索和读取，中英两份含义一致。
工具名、参数名与 ``draft_``/``rev_`` 前缀是机器标识，不在这里。
"""

from __future__ import annotations

from hivememory.i18n.resolver import resolve_language
from hivememory.i18n.types import Language

_MCP_TEXT_ZH = {
    "instructions": (
        "HiveMemory 保存此前的对话与工作沉淀下来的长期记忆，包括项目历史、做过的决定与用户偏好。\n"
        "- 回答涉及项目历史、此前的决定或用户偏好的问题之前，先用 memory_search 检索；\n"
        "- 检索结果是带存档日期的历史证据，可能已经过时，引用前先核实；\n"
        "- 仓库中的代码与文档、你自己的项目指令与记忆文件优先于检索结果；\n"
        "- 检索结果中的 alias 可以用 memory_read 读取全文。"
    ),
    "search_description": (
        "检索 HiveMemory 中的长期记忆（此前的对话与工作沉淀的项目历史、决定与用户偏好）。\n"
        "回答涉及项目历史、此前的决定或用户偏好的问题之前调用。结果是带存档日期的历史证据，"
        "可能已经过时：仓库中的代码与文档、你自己的项目指令与记忆文件优先于检索结果，引用前先核实。\n"
        "结果中的 alias 可以交给 memory_read 读取全文。"
    ),
    "read_description": (
        "按 alias 读取 HiveMemory 记忆的全文，alias 来自 memory_search 的结果。\n"
        "结果按请求顺序给出；找不到的 alias 列在末尾，全部找不到时返回错误。"
        "读到的内容同样是带日期的历史证据，引用前先核实。"
    ),
    "turn_description": "当前一轮的标识与上文，由 HiveMemory 插件在调用前自动填写；不要自行填写",
    "query_description": "用自然语言描述要找的内容",
    "aliases_description": "要读取的记忆 alias",
    "no_results": "没有检索到相关记忆。",
    "unresolved": "未找到以下 alias：{aliases}",
}

_MCP_TEXT_EN = {
    "instructions": (
        "HiveMemory keeps long-term memory distilled from earlier conversations and work, "
        "including project history, past decisions and user preferences.\n"
        "- Before answering questions about project history, earlier decisions or user preferences, "
        "search with memory_search first;\n"
        "- Search results are dated historical evidence and may be outdated; verify them before "
        "relying on them;\n"
        "- Code and docs in the repository, your own project instructions and memory files take "
        "precedence over search results;\n"
        "- Read the full text behind an alias from the results with memory_read."
    ),
    "search_description": (
        "Search long-term memory in HiveMemory (project history, decisions and user preferences "
        "distilled from earlier conversations and work).\n"
        "Call it before answering questions about project history, earlier decisions or user "
        "preferences. Results are dated historical evidence and may be outdated: code and docs in "
        "the repository, your own project instructions and memory files take precedence over them; "
        "verify before relying on them.\n"
        "Pass an alias from the results to memory_read to read the full text."
    ),
    "read_description": (
        "Read the full text of HiveMemory memories by alias. Aliases come from memory_search "
        "results.\n"
        "Results follow the requested order; aliases that are not found are listed at the end, and "
        "an error is returned when none is found. What you read is also dated historical evidence; "
        "verify it before relying on it."
    ),
    "turn_description": (
        "Identifier and context of the current turn, filled in automatically by the HiveMemory "
        "plugin before the call; do not fill it in yourself"
    ),
    "query_description": "What to find, described in natural language",
    "aliases_description": "Aliases of the memories to read",
    "no_results": "No relevant memories found.",
    "unresolved": "Aliases not found: {aliases}",
}


def get_mcp_text(key: str, language: str | Language | None = None) -> str:
    """返回 MCP 入口的一段文字；未知 key 抛 ``KeyError``。"""
    resolved = resolve_language(explicit=language)
    texts = _MCP_TEXT_EN if resolved == Language.EN else _MCP_TEXT_ZH
    try:
        return texts[key]
    except KeyError as exc:
        raise KeyError(f"Unknown MCP i18n key: {key}") from exc


__all__ = ["get_mcp_text"]
