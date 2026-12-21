"""Inline tools: plain Python callables the model may call, executed in this process.

A tool's definition (name, description, JSON Schema for its parameters) is
derived from its signature and docstring; when the model calls it the sidecar
hands the arguments back over the JSONL pipe (see docs/sidecar.md), the
callable runs here, and its result goes back as the tool result.
"""

import inspect
import json
from collections.abc import Callable, Mapping
from typing import Any

from pydantic import ConfigDict, create_model

Tool = Callable[..., object]
"""A tool: sync or async callable. Return ``str`` for text, anything else for JSON, ``None`` for "OK"."""

ToolResult = dict[str, Any]
"""The agent-tool result shape: ``{"content": [{"type": "text", "text": ...}], "isError"?: True}```"""


def tool_definition(fn: Tool) -> dict[str, Any]:
    """Name, docstring description and parameter JSON Schema of ``fn``."""
    name = tool_name(fn)
    fields: dict[str, Any] = {}
    for pname, param in inspect.signature(fn).parameters.items():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            raise TypeError(f"tool {name!r} is variadic; tools take named parameters only")
        annotation = Any if param.annotation is inspect.Parameter.empty else param.annotation
        fields[pname] = (
            annotation,
            param.default if param.default is not inspect.Parameter.empty else ...,
        )
    schema = create_model(  # type: ignore[call-overload]
        name, __config__=ConfigDict(protected_namespaces=()), **fields
    ).model_json_schema()
    # pydantic's auto titles are noise to the model
    schema.pop("title", None)
    for prop in schema.get("properties", {}).values():
        prop.pop("title", None)
    return {"name": name, "description": inspect.getdoc(fn) or "", "parameters": schema}


def tool_name(fn: Tool) -> str:
    """The function's name; a tool without one (a ``functools.partial``) is not a tool."""
    name = getattr(fn, "__name__", None)
    if not isinstance(name, str):
        raise TypeError(f"tool {fn!r} has no name; pass a def or async def")
    return name


async def call_tool(fn: Tool, args: Mapping[str, Any]) -> ToolResult:
    """Run ``fn`` with ``args`` and shape the outcome the way the agent shows it to the model:
    an exception becomes an error result carrying its message, never a crash."""
    try:
        returned = fn(**args)
        if inspect.isawaitable(returned):
            returned = await returned
        return {"content": [{"type": "text", "text": _as_text(returned)}]}
    except Exception as exc:  # noqa: BLE001 — the tool's failure is the model's to see
        return {
            "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
            "isError": True,
        }


def _as_text(returned: object) -> str:
    if returned is None:
        return "OK"
    if isinstance(returned, str):
        return returned
    return json.dumps(returned, ensure_ascii=False)


class Toolset:
    """The tools bound to one agent, by name — what the process routes ``tool_call`` records to."""

    __slots__ = ("__weakref__", "handlers")

    def __init__(self, tools: list[Tool]) -> None:
        self.handlers: dict[str, Tool] = {tool_name(fn): fn for fn in tools}

    def definitions(self) -> list[dict[str, Any]]:
        return [tool_definition(fn) for fn in self.handlers.values()]

    def get(self, name: object) -> Tool | None:
        return self.handlers.get(name) if isinstance(name, str) else None
