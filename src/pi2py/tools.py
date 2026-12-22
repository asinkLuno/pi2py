"""Inline tools: plain Python callables the model may call, executed in this process.

A tool's definition (name, description, JSON Schema for its parameters) is
derived from its signature and docstring; when the model calls it the sidecar
hands the arguments back over the JSONL pipe (see docs/sidecar.md), the
arguments are validated through the same Pydantic model, the callable runs
here, and its result goes back as the tool result.
"""

import inspect
import json
import logging
from collections.abc import Callable, Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError, create_model

log = logging.getLogger(__name__)

Tool = Callable[..., object]
"""A tool: sync or async callable. Return ``str`` for text, anything else for JSON, ``None`` for "OK"."""

ToolResult = dict[str, Any]
"""The agent-tool result shape: ``{"content": [{"type": "text", "text": ...}], "isError"?: True}```"""


def _args_model(fn: Tool) -> type[BaseModel]:
    """Build the Pydantic model representing ``fn``'s named parameters."""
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
    return create_model(  # type: ignore[call-overload]
        name, __config__=ConfigDict(protected_namespaces=(), extra="forbid"), **fields
    )


def _schema_from_model(model: type[BaseModel]) -> dict[str, Any]:
    schema = model.model_json_schema()
    # pydantic's auto titles and additionalProperties noise are unnecessary for the model
    schema.pop("title", None)
    schema.pop("additionalProperties", None)
    for prop in schema.get("properties", {}).values():
        prop.pop("title", None)
    return schema


def tool_definition(fn: Tool) -> dict[str, Any]:
    """Name, docstring description and parameter JSON Schema of ``fn``."""
    model = _args_model(fn)
    return {
        "name": tool_name(fn),
        "description": inspect.getdoc(fn) or "",
        "parameters": _schema_from_model(model),
    }


def tool_name(fn: Tool) -> str:
    """The function's name; a tool without one (a ``functools.partial``) is not a tool."""
    name = getattr(fn, "__name__", None)
    if not isinstance(name, str):
        raise TypeError(f"tool {fn!r} has no name; pass a def or async def")
    return name


async def call_tool(
    fn: Tool, args: Mapping[str, Any], *, validator: type[BaseModel] | None = None
) -> ToolResult:
    """Validate ``args``, run ``fn``, and shape the outcome the way the agent shows it to the model.

    Validation errors and exceptions become ``isError`` results carrying their
    message so the model can self-correct, never a process crash.
    """
    model = validator if validator is not None else _args_model(fn)
    try:
        parsed = model.model_validate(dict(args))
    except ValidationError as exc:
        return {
            "content": [{"type": "text", "text": f"ValidationError: {exc}"}],
            "isError": True,
        }
    kwargs = {field: getattr(parsed, field) for field in type(parsed).model_fields}
    try:
        returned = fn(**kwargs)
        if inspect.isawaitable(returned):
            returned = await returned
        return {"content": [{"type": "text", "text": _as_text(returned)}]}
    except Exception as exc:  # noqa: BLE001 — the tool's failure is the model's to see
        log.warning("tool %s raised %s: %s", tool_name(fn), type(exc).__name__, exc)
        return {
            "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
            "isError": True,
        }


def _as_text(returned: object) -> str:
    if returned is None:
        return "OK"
    if isinstance(returned, str):
        return returned
    if isinstance(returned, BaseModel):
        return returned.model_dump_json()
    return json.dumps(returned, ensure_ascii=False)


class Toolset:
    """The tools bound to one agent, by name — what the process routes ``tool_call`` records to."""

    __slots__ = ("__weakref__", "_models", "handlers")

    def __init__(self, tools: list[Tool]) -> None:
        self.handlers: dict[str, Tool] = {}
        self._models: dict[str, type[BaseModel]] = {}
        for fn in tools:
            name = tool_name(fn)
            if name in self.handlers:
                raise ValueError(f"duplicate tool name {name!r}")
            self.handlers[name] = fn
            self._models[name] = _args_model(fn)

    def definitions(self) -> list[dict[str, Any]]:
        return [
            {
                "name": name,
                "description": inspect.getdoc(fn) or "",
                "parameters": _schema_from_model(self._models[name]),
            }
            for name, fn in self.handlers.items()
        ]

    def get(self, name: object) -> Tool | None:
        return self.handlers.get(name) if isinstance(name, str) else None

    async def invoke(self, name: str, args: Mapping[str, Any]) -> ToolResult:
        """Validate and invoke the bound tool ``name`` using its prebuilt model."""
        return await call_tool(self.handlers[name], args, validator=self._models[name])
