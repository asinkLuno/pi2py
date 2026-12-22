"""Structured output: ask for JSON, pull it out of the reply, validate it.

pi's agent runtime has no native schema mode, so the schema rides in the
system prompt and the reply is parsed on the Python side; a failed parse
or validation is fed back to the model for a retry (:class:`pi2py.Agent`
owns the retry loop).
"""

import json
from typing import Any

from pydantic import BaseModel, ValidationError

from pi2py.errors import Pi2pyError

__all__ = ("StructuredOutputError", "extract_json", "parse_structured", "schema_prompt")

_FENCE = "```"


class StructuredOutputError(Pi2pyError):
    """The model's reply held no JSON, or JSON that does not fit the schema."""


def schema_prompt(schema: type[BaseModel]) -> str:
    """System-prompt addition requesting one JSON document of ``schema``."""
    return (
        "Respond with a single JSON document that validates against this JSON Schema. "
        "Output only the JSON — no prose, no code fences.\n"
        f"{json.dumps(schema.model_json_schema(), ensure_ascii=False)}"
    )


def extract_json(text: str) -> Any:
    """The first JSON value in ``text``: whole text, a fenced block, or embedded.

    An embedded value is located by bracket balancing with string awareness,
    so braces inside strings never end the span.
    """
    candidates = [text.strip()]
    candidates += _fenced_blocks(text)
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except ValueError:
            pass
    for span in _spans(text):
        try:
            return json.loads(span)
        except ValueError:
            continue
    raise StructuredOutputError(f"no JSON value found in model reply: {text[:200]!r}")


def parse_structured(text: str, schema: type[BaseModel]) -> Any:
    """Extract JSON from ``text`` and validate it as ``schema``."""
    value = extract_json(text)
    try:
        return schema.model_validate(value)
    except ValidationError as exc:
        raise StructuredOutputError(f"reply does not match {schema.__name__}: {exc}") from exc


def _fenced_blocks(text: str) -> list[str]:
    blocks: list[str] = []
    parts = text.split(_FENCE)
    for i in range(1, len(parts) - 1, 2):
        block = parts[i]
        block = block.removeprefix("json")
        blocks.append(block.strip())
    return blocks


def _spans(text: str) -> list[str]:
    """Top-level balanced ``{...}`` / ``[...]`` spans, in order of opening."""
    spans: list[str] = []
    i, n = 0, len(text)
    while i < n:
        if text[i] not in "{[":
            i += 1
            continue
        end = _balanced_end(text, i)
        if end is None:
            i += 1
            continue
        spans.append(text[i : end + 1])
        i = end + 1
    return spans


def _balanced_end(text: str, start: int) -> int | None:
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                return i
    return None
