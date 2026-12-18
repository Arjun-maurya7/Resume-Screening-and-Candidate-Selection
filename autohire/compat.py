"""Non-invasive compatibility aliases for legacy LangChain 0.1 imports in `demo/`."""

from __future__ import annotations

import sys
import types


def register_legacy_langchain_aliases() -> None:
    """Register idempotent `sys.modules` aliases so `demo/*` works unchanged on LangChain 1.x."""
    import langchain
    import langchain.agents
    import langchain_classic.agents.output_parsers as classic_output_parsers
    import langchain_classic.tools.render as classic_tools_render
    import langchain_core.agents as core_agents
    import langchain_core.messages as core_messages
    import langchain_core.prompts as core_prompts
    import langchain_core.tools as core_tools
    import langchain_text_splitters

    schema_mod = sys.modules.get("langchain.schema")
    if schema_mod is None:
        schema_mod = types.ModuleType("langchain.schema")
        schema_mod.HumanMessage = core_messages.HumanMessage
        schema_mod.SystemMessage = core_messages.SystemMessage
        schema_mod.AIMessage = core_messages.AIMessage
        sys.modules["langchain.schema"] = schema_mod

    schema_agent_mod = sys.modules.get("langchain.schema.agent")
    if schema_agent_mod is None:
        schema_agent_mod = types.ModuleType("langchain.schema.agent")
        schema_agent_mod.AgentFinish = core_agents.AgentFinish
        schema_mod.agent = schema_agent_mod
        sys.modules["langchain.schema.agent"] = schema_agent_mod

    tools_mod = sys.modules.get("langchain.tools")
    if tools_mod is None:
        tools_mod = types.ModuleType("langchain.tools")
        tools_mod.render = classic_tools_render
        sys.modules["langchain.tools"] = tools_mod

    sys.modules.setdefault("langchain.text_splitter", langchain_text_splitters)
    sys.modules.setdefault("langchain.prompts", core_prompts)
    sys.modules.setdefault("langchain.agents.output_parsers", classic_output_parsers)
    sys.modules.setdefault("langchain.tools.render", classic_tools_render)

    if not hasattr(langchain.agents, "tool"):
        langchain.agents.tool = core_tools.tool
