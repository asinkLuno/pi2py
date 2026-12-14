"""Tidy per-attempt message logs: what an AI node said, thought and called, in order.

The sidecar streams fine-grained events (text deltas, tool lifecycle). A
:class:`MessageLog` folds them into whole messages — the same shape pi uses,
minus signatures and provider details — and yields small patch operations
(``set`` / ``delta``) so a live viewer can follow along. The finished log is
what the harness stores as the attempt's ``messages`` artifact.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pi2py.agent import RunEvent

MESSAGES_ARTIFACT = "messages"


def _text_of(content: object) -> str:
    """Plain text of a message's ``content`` (a string or a list of blocks)."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "".join(
        block.get("text", "")
        for block in content
        if isinstance(block, Mapping)
        and block.get("type") == "text"
        and isinstance(block.get("text"), str)
    )


def tidy(message: Mapping[str, Any]) -> dict[str, Any] | None:
    """One stored message, or ``None`` for roles that carry nothing to show."""
    role = message.get("role")
    if role == "assistant":
        blocks: list[dict[str, Any]] = []
        for block in message.get("content") or []:
            if not isinstance(block, Mapping):
                continue
            kind = block.get("type")
            if kind == "text" and isinstance(block.get("text"), str):
                blocks.append({"type": "text", "text": block["text"]})
            elif kind == "thinking" and isinstance(block.get("thinking"), str):
                blocks.append({"type": "thinking", "thinking": block["thinking"]})
            elif kind == "toolCall":
                blocks.append(
                    {
                        "type": "toolCall",
                        "id": str(block.get("id", "")),
                        "name": str(block.get("name", "")),
                        "arguments": block.get("arguments"),
                    }
                )
        return {"role": "assistant", "model": message.get("model"), "blocks": blocks}
    if role == "toolResult":
        return {
            "role": "toolResult",
            "toolCallId": str(message.get("toolCallId", "")),
            "toolName": str(message.get("toolName", "")),
            "content": _text_of(message.get("content")),
            "isError": bool(message.get("isError")),
            "durationMs": message.get("durationMs"),
        }
    if role == "user":
        return {"role": "user", "text": _text_of(message.get("content"))}
    return None


class MessageLog:
    """Folds streamed events into messages; each :meth:`feed` returns the patches it caused."""

    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []
        self._streaming: int | None = None  # index of the assistant message being written

    def extend(self, raw_messages: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Append already-finished messages (the ``run()`` path); returns the ``set`` patches."""
        ops: list[dict[str, Any]] = []
        for raw in raw_messages:
            message = tidy(raw)
            if message is not None:
                self._put(message, ops)
        return ops

    def feed(self, event: RunEvent) -> list[dict[str, Any]]:
        kind = event.type
        if kind == "message_start":
            message = event.message
            if message is not None and message.get("role") == "assistant":
                self._streaming = len(self.messages)
                return self._put({"role": "assistant", "model": message.get("model"), "blocks": []})
        elif kind == "message_update" and self._streaming is not None:
            index = self._streaming
            delta = event.delta or event.thinking_delta
            if delta:
                field = "text" if event.delta else "thinking"
                self._grow(index, field, delta)
                return [{"op": "delta", "index": index, "field": field, "delta": delta}]
        elif kind == "message_end":
            message = event.message
            if message is None:
                return []
            if message.get("role") == "assistant" and self._streaming is not None:
                index, self._streaming = self._streaming, None
                clean = tidy(message)
                if clean is not None:
                    self.messages[index] = clean
                return [{"op": "set", "index": index, "message": clean}]
            self._streaming = None
            clean = tidy(message)
            return self._put(clean, []) if clean is not None else []
        return []

    def _grow(self, index: int, field: str, delta: str) -> None:
        blocks = self.messages[index]["blocks"]
        if not blocks or blocks[-1]["type"] != field:
            blocks.append({"type": field, field: ""})
        blocks[-1][field] += delta

    def _put(
        self, message: dict[str, Any], ops: list[dict[str, Any]] | None = None
    ) -> list[dict[str, Any]]:
        ops = [] if ops is None else ops
        """Append, or replace the tool result already recorded for the same call."""
        index = len(self.messages)
        if message["role"] == "toolResult":
            for i, existing in enumerate(self.messages):
                if (
                    existing["role"] == "toolResult"
                    and existing["toolCallId"] == message["toolCallId"]
                ):
                    index = i
                    break
        if index == len(self.messages):
            self.messages.append(message)
        else:
            self.messages[index] = message
        return [*ops, {"op": "set", "index": index, "message": message}]
