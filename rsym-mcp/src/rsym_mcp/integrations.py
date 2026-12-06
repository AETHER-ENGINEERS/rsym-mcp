"""
Zero-dependency Python agent framework & frontier SDK integrations for rsym-mcp.

Supports:
  - OpenAI tool calling (`get_openai_tools`)
  - Anthropic tool use (`get_anthropic_tools`)
  - Gemini function calling (`get_gemini_tools`)
  - Unified in-process dispatcher (`execute_tool_call`)
  - LangGraph / LangChain (`as_langchain_tools` — wraps `StructuredTool` if installed, else duck-typed callable)
  - CrewAI (`as_crewai_tools` — wraps `BaseTool` if installed, else duck-typed callable with `._run`)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from .engine import RsymEngine
from .protocol import TOOL_DEFINITIONS, dispatch_tool_call


def get_openai_tools() -> list[dict[str, Any]]:
    """Return OpenAI Chat Completions / Responses API function-calling tool schemas."""
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["inputSchema"],
            },
        }
        for tool in TOOL_DEFINITIONS
    ]


def get_anthropic_tools() -> list[dict[str, Any]]:
    """Return Anthropic Messages API tool definitions."""
    return [
        {
            "name": tool["name"],
            "description": tool["description"],
            "input_schema": tool["inputSchema"],
        }
        for tool in TOOL_DEFINITIONS
    ]


def get_gemini_tools() -> list[dict[str, Any]]:
    """Return Gemini function_declarations tool definitions."""
    return [
        {
            "function_declarations": [
                {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["inputSchema"],
                }
                for tool in TOOL_DEFINITIONS
            ]
        }
    ]


def execute_tool_call(
    engine: RsymEngine,
    tool_name: str,
    arguments: dict[str, Any] | str | None,
) -> tuple[bool, str]:
    """
    Execute an RSYM tool call directly in-process (no MCP subprocess required).

    Returns `(ok, text_output)`. Accepts either a dict or a raw JSON string of arguments
    as returned by OpenAI / Anthropic / Gemini tool-call payloads.
    """
    if arguments is None:
        parsed_args: dict[str, Any] = {}
    elif isinstance(arguments, str):
        try:
            loaded = json.loads(arguments)
        except json.JSONDecodeError as exc:
            return False, f"Invalid JSON arguments for {tool_name}: {exc}"
        if not isinstance(loaded, dict):
            return False, f"Tool arguments for {tool_name} must decode to a JSON object."
        parsed_args = loaded
    elif isinstance(arguments, dict):
        parsed_args = arguments
    else:
        return False, f"Unsupported argument type for {tool_name}: {type(arguments).__name__}"

    result = dispatch_tool_call(engine, tool_name, parsed_args)
    is_error = bool(result.get("isError", False))
    content = result.get("content") or []
    text = "\n".join(str(block.get("text", "")) for block in content if isinstance(block, dict)).strip()
    return (not is_error), text


@dataclass
class RsymToolAdapter:
    """Framework-agnostic callable tool compatible with LangGraph, LangChain, and CrewAI conventions."""

    name: str
    description: str
    args_schema: dict[str, Any]
    _fn: Callable[[dict[str, Any]], str]

    def invoke(self, tool_input: dict[str, Any] | str) -> str:
        if isinstance(tool_input, str):
            loaded = json.loads(tool_input)
            return self._fn(loaded if isinstance(loaded, dict) else {})
        return self._fn(tool_input)

    def _run(self, **kwargs: Any) -> str:
        return self._fn(kwargs)

    def __call__(self, **kwargs: Any) -> str:
        return self._fn(kwargs)


def _make_adapters(engine: RsymEngine) -> list[RsymToolAdapter]:
    adapters: list[RsymToolAdapter] = []
    for spec in TOOL_DEFINITIONS:
        tool_name = str(spec["name"])

        def _make_runner(name: str) -> Callable[[dict[str, Any]], str]:
            def _runner(payload: dict[str, Any]) -> str:
                _, text = execute_tool_call(engine, name, payload)
                return text

            return _runner

        adapters.append(
            RsymToolAdapter(
                name=tool_name,
                description=str(spec["description"]),
                args_schema=dict(spec["inputSchema"]),
                _fn=_make_runner(tool_name),
            )
        )
    return adapters


def as_langchain_tools(engine: RsymEngine) -> list[Any]:
    """
    Return LangGraph / LangChain-ready tools for all 5 RSYM memory operations.

    If `langchain_core.tools.StructuredTool` is installed, returns native `StructuredTool`
    instances; otherwise returns zero-dependency `RsymToolAdapter` callables supporting `.invoke()`.
    """
    adapters = _make_adapters(engine)
    try:
        from langchain_core.tools import StructuredTool  # type: ignore[import-not-found]
    except ImportError:
        return adapters

    lc_tools: list[Any] = []
    for ad in adapters:
        def _bind(adapter: RsymToolAdapter) -> Callable[..., str]:
            def _call(**kwargs: Any) -> str:
                return adapter.invoke(kwargs)
            return _call

        lc_tools.append(
            StructuredTool.from_function(
                func=_bind(ad),
                name=ad.name,
                description=ad.description,
            )
        )
    return lc_tools


def as_crewai_tools(engine: RsymEngine) -> list[Any]:
    """
    Return CrewAI-ready tools for all 5 RSYM memory operations.

    If `crewai.tools.BaseTool` is installed, returns native `BaseTool` instances;
    otherwise returns zero-dependency `RsymToolAdapter` callables supporting `._run(**kwargs)`.
    """
    adapters = _make_adapters(engine)
    try:
        from crewai.tools import BaseTool  # type: ignore[import-not-found]
    except ImportError:
        return adapters

    crew_tools: list[Any] = []
    for ad in adapters:
        class _CrewRsymTool(BaseTool):  # type: ignore[misc,valid-type]
            name: str = ad.name
            description: str = ad.description

            def _run(self, **kwargs: Any) -> str:
                return ad._run(**kwargs)

        crew_tools.append(_CrewRsymTool())
    return crew_tools
