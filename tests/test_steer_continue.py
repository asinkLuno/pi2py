"""Mid-run steering and continuation.

Payload/validation tests are pure Python (a recording stub answers like a
sidecar). The end-to-end tests run the real sidecar against a local fake
OpenAI chat-completions SSE endpoint:

- steer: turn 1 is held open until the test has steered the resident
  session, so the steering message is guaranteed to land mid-run; turn 2
  must carry it as a user message.
- continue: a follow-up steered while the session is idle must sit in the
  queue until ``continue_()`` drains it into a second model call.
"""

import asyncio
import json
import os
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any

import pytest

from pi2py import Agent, Reply

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pi2py.tools import Toolset
    from pi2py.transport import Record

NODE = shutil.which("node") or os.environ.get("PI2PY_NODE")
needs_node = pytest.mark.skipif(NODE is None, reason="Node.js not available")


class _RecordingProcess:
    """Records (command, payload) pairs; replies like a sidecar run."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.started = False
        self.closed = False
        self.bound: dict[str, Toolset] = {}

    async def start(self) -> None:
        self.started = True

    def bind_tools(self, scope: str, tools: Toolset) -> None:
        self.bound[scope] = tools

    async def request(
        self,
        command: str,
        payload: Mapping[str, object] | None = None,
        *,
        timeout: float | None = None,  # noqa: ASYNC109
        on_event: object = None,
    ) -> Record:
        self.calls.append((command, dict(payload or {})))
        return {"content": "done", "messages": [], "newMessages": []}

    async def close(self, timeout: float = 5.0) -> None:  # noqa: ASYNC109
        self.closed = True


# --- command payloads ---------------------------------------------------------


async def test_steer_and_continue_target_the_agent() -> None:
    proc = _RecordingProcess()
    agent = Agent(model="m", provider={"id": "p", "baseUrl": "https://p.test/v1"}, process=proc)
    await agent.steer("focus on performance")
    await agent.steer("queue this", follow_up=True)
    out = await agent.continue_run()
    session_id = proc.calls[0][1]["sessionId"]
    assert proc.calls == [
        (
            "agent.steer",
            {"sessionId": session_id, "text": "focus on performance", "followUp": False},
        ),
        ("agent.steer", {"sessionId": session_id, "text": "queue this", "followUp": True}),
        ("agent.continue", {"sessionId": session_id}),
    ]
    assert isinstance(out, Reply)
    assert out.content == "done"


# --- end to end ---------------------------------------------------------------


class _ScriptedOpenAI:
    """Fake OpenAI SSE endpoint with per-request scripted turns.

    The turn function receives the request body and the 1-based request
    count; it returns a list of SSE chunk dicts. Turn 1 of the steer test
    blocks on ``release`` so the test can steer before it finishes.
    """

    def __init__(self, turn) -> None:
        self._turn = turn
        self.requests: list[dict] = []
        self.release = threading.Event()
        self._lock = threading.Lock()

    def handler(self) -> type[BaseHTTPRequestHandler]:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length))
                with fake._lock:
                    fake.requests.append(body)
                    count = len(fake.requests)
                if count == 1:
                    fake.release.wait(timeout=10)
                chunks = fake._turn(body, count)
                payload = (
                    b"".join(f"data: {json.dumps(c)}\n\n".encode() for c in chunks)
                    + b"data: [DONE]\n\n"
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: object) -> None:
                pass

        return Handler


def _fake_provider(port: int) -> dict[str, Any]:
    return {
        "id": "fake",
        "name": "Fake",
        "baseUrl": f"http://127.0.0.1:{port}",
        "api": "openai-completions",
        "apiKey": "test-key",
        "models": [
            {
                "id": "fake-model",
                "name": "Fake Model",
                "reasoning": False,
                "input": ["text"],
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                "contextWindow": 128000,
                "maxTokens": 4096,
            }
        ],
    }


@needs_node
async def test_steer_injects_into_a_running_turn() -> None:
    def turn(body: dict, count: int) -> list[dict]:
        if count == 1:
            return [
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": "first"},
                            "finish_reason": None,
                        }
                    ]
                },
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            ]
        return [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "second"},
                        "finish_reason": None,
                    }
                ]
            },
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]

    fake = _ScriptedOpenAI(turn)
    server = ThreadingHTTPServer(("127.0.0.1", 0), fake.handler())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        agent = Agent(model="fake-model", provider=_fake_provider(server.server_address[1]))
        task = asyncio.create_task(agent.prompt("do the task"))
        # Wait until the model call is in flight, then steer mid-run.
        deadline = time.monotonic() + 10
        while not fake.requests and time.monotonic() < deadline:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        await agent.steer("focus on performance")
        fake.release.set()
        out = [await asyncio.wait_for(task, timeout=30)]
        assert out[0].content == "second"
        second = fake.requests[1]
        assert any(
            m.get("role") == "user" and "focus on performance" in str(m.get("content", ""))
            for m in second["messages"]
        )
    finally:
        server.shutdown()


@needs_node
async def test_continue_delivers_queued_follow_up() -> None:
    """``continue_run()`` drains a queued follow-up into a new model turn."""

    def turn(body: dict, count: int) -> list[dict]:
        if count == 1:
            return [
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": "first"},
                            "finish_reason": None,
                        }
                    ]
                },
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            ]
        return [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "second turn"},
                        "finish_reason": None,
                    }
                ]
            },
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]

    fake = _ScriptedOpenAI(turn)
    server = ThreadingHTTPServer(("127.0.0.1", 0), fake.handler())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        agent = Agent(model="fake-model", provider=_fake_provider(server.server_address[1]))
        first = await agent.prompt("start the task")
        assert first.content == "first"
        # No turn in flight: the follow-up waits in the queue.
        await agent.steer("and then refine it", follow_up=True)
        resumed = await agent.continue_run()
        assert len(fake.requests) == 2
        assert resumed.content == "second turn"
        second = fake.requests[1]
        assert any(
            m.get("role") == "user" and "refine it" in str(m.get("content", ""))
            for m in second["messages"]
        )
        assert resumed.messages == first.messages + resumed.new_messages
    finally:
        server.shutdown()


@needs_node
async def test_second_prompt_replays_the_conversation() -> None:
    """The agent owns the transcript: turn two sends turn one back to the model."""

    def turn(body: dict, count: int) -> list[dict]:
        text = "first" if count == 1 else "second"
        return [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": text},
                        "finish_reason": None,
                    }
                ]
            },
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]

    fake = _ScriptedOpenAI(turn)
    fake.release.set()
    server = ThreadingHTTPServer(("127.0.0.1", 0), fake.handler())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        agent = Agent(model="fake-model", provider=_fake_provider(server.server_address[1]))
        first = await agent.prompt("one")
        second = await agent.prompt("two")
    finally:
        server.shutdown()
    assert agent.messages == second.messages
    assert [m["role"] for m in fake.requests[1]["messages"]] == ["user", "assistant", "user"]
    assert [m["content"][0]["text"] for m in second.messages] == ["one", "first", "two", "second"]
    assert len(second.new_messages) == 2
    assert first.usage is not None
    assert second.usage is not None
