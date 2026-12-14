"""Structured output helpers: schema prompt and JSON extraction."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from pi2py.structured import StructuredOutputError, extract_json, parse_structured, schema_prompt


class Score(BaseModel):
    total: int
    notes: str = ""


def test_schema_prompt_embeds_json_schema() -> None:
    prompt = schema_prompt(Score)
    assert '"total"' in prompt
    assert "JSON" in prompt


def test_extract_json_handles_raw_fenced_and_embedded() -> None:
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('Sure:\n```json\n{"a": [1, 2]}\n```\ndone') == {"a": [1, 2]}
    assert extract_json('prefix {"a": {"b": "}"}} suffix') == {"a": {"b": "}"}}
    assert extract_json("[1, 2]") == [1, 2]


def test_extract_json_rejects_text_without_json() -> None:
    with pytest.raises(StructuredOutputError, match="no JSON"):
        extract_json("no json here")


def test_parse_structured_validates_against_schema() -> None:
    assert parse_structured('{"total": 7, "notes": "ok"}', Score) == Score(total=7, notes="ok")
    with pytest.raises(StructuredOutputError, match="total"):
        parse_structured('{"total": "high"}', Score)


def test_extract_json_is_deterministic_for_nested_braces() -> None:
    text = 'x {"a": {"b": 1}} y {"c": 2}'
    assert extract_json(text) == {"a": {"b": 1}}
