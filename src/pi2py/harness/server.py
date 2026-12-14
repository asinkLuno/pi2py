"""A local web UI for a :class:`~pi2py.harness.graph.Harness`: the graph as a mermaid
diagram with the running node highlighted, plus every recorded run and attempt.

``with h.serve() as (url, events): …`` starts the server on a free port; the page
is a static React app (``ui/``, built into ``ui/dist``) that reads the JSON
endpoints below and follows ``/api/events`` (server-sent events).

The UI bundle is optional: the API works without it and ``GET /`` then explains
how to build it.
"""

from __future__ import annotations

import json
import queue
import threading
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from pydantic import BaseModel

from pi2py.harness.db import StoreError

if TYPE_CHECKING:
    from pi2py.harness.graph import Harness

STATIC_DIR = Path(__file__).resolve().parent / "ui" / "dist"
_NO_UI = (
    "The harness UI is not built. From the repository root run:\n"
    "  cd ui && yarn && yarn build\n"
    "The JSON API under /api/ works regardless.\n"
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return str(value)


def _dumps(value: Any) -> str:
    return json.dumps(value, default=_jsonable, ensure_ascii=False)


@dataclass
class EventHub:
    """Fans harness events out to every subscriber; keeps recent ones for latecomers."""

    history: list[dict[str, Any]] = field(default_factory=list)
    _subscribers: list[queue.Queue[dict[str, Any]]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def publish(self, event: dict[str, Any]) -> None:
        with self._lock:
            self.history.append(event)
            for sub in self._subscribers:
                sub.put(event)

    def subscribe(self) -> queue.Queue[dict[str, Any]]:
        sub: queue.Queue[dict[str, Any]] = queue.Queue()
        with self._lock:
            for event in self.history:
                sub.put(event)
            self._subscribers.append(sub)
        return sub

    def unsubscribe(self, sub: queue.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._subscribers = [s for s in self._subscribers if s is not sub]


class _Server(ThreadingHTTPServer):
    daemon_threads = False  # server_close() waits for handlers; the SSE handler polls _closing


class HarnessServer:
    """Serves one harness's graph, runs, attempts and live events on localhost."""

    def __init__(self, harness: Harness[Any, Any, Any], *, port: int = 0) -> None:
        self.harness = harness
        self.hub = EventHub()
        self._previous = harness.on_event
        harness.on_event = self._publish
        self._http = _Server(("127.0.0.1", port), self._handler())
        self._closing = threading.Event()
        self._thread = threading.Thread(
            target=self._http.serve_forever, name="pi2py-harness-ui", daemon=True
        )

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._http.server_address[1]}"

    def _publish(self, event: dict[str, Any]) -> None:
        if self._previous is not None:
            self._previous(event)
        self.hub.publish(event)

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._closing.set()
        self._http.shutdown()
        self._http.server_close()  # joins request threads, so no request outlives the store
        self.harness.on_event = self._previous

    def __enter__(self) -> tuple[str, queue.Queue[dict[str, Any]]]:
        self.start()
        return self.url, self.hub.subscribe()

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- routing ---------------------------------------------------------------

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                path = urlsplit(self.path).path
                try:
                    if path == "/api/events":
                        self._events()
                    elif path.startswith("/api/"):
                        self._json(self._api(path))
                    else:
                        self._static(path)
                except StoreError as e:
                    self._json({"error": str(e)}, HTTPStatus.NOT_FOUND)

            def _api(self, path: str) -> Any:
                h = server.harness
                parts = path.strip("/").split("/")  # ["api", ...]
                if path == "/api/graph":
                    return {"name": h.name, "mermaid": h.render(), "nodes": h.node_ids}
                if path == "/api/runs":
                    return [_run(r) for r in h.runs()]
                if len(parts) == 4 and parts[2].isdigit() and parts[3] == "attempts":
                    run_id = int(parts[2])
                    h.store.get_run(run_id)
                    return [_attempt(a) for a in h.attempts(run_id)]
                if len(parts) == 4 and parts[2].isdigit() and parts[3] == "messages":
                    attempt_id = int(parts[2])
                    h.store.get_attempt(attempt_id)  # 404 for unknown ids
                    return h.messages(attempt_id)
                raise StoreError(f"unknown resource {path!r}")

            def _json(self, data: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
                body = _dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _events(self) -> None:
                sub = server.hub.subscribe()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                try:
                    while not server._closing.is_set():
                        event = sub.get(timeout=0.5)
                        self.wfile.write(f"data: {_dumps(event)}\n\n".encode())
                        self.wfile.flush()
                except (queue.Empty, OSError):
                    pass
                finally:
                    server.hub.unsubscribe(sub)

            def _static(self, path: str) -> None:
                rel = "index.html" if path == "/" else path.lstrip("/")
                target = (STATIC_DIR / rel).resolve()
                if not target.is_file() or not target.is_relative_to(STATIC_DIR.resolve()):
                    self._json(
                        {"error": _NO_UI.strip()}
                        if rel == "index.html"
                        else {"error": "not found"},
                        HTTPStatus.SERVICE_UNAVAILABLE
                        if rel == "index.html"
                        else HTTPStatus.NOT_FOUND,
                    )
                    return
                body = target.read_bytes()
                kind = (
                    "text/javascript"
                    if target.suffix == ".js"
                    else {
                        ".css": "text/css",
                        ".html": "text/html",
                        ".svg": "image/svg+xml",
                        ".json": "application/json",
                        ".woff2": "font/woff2",
                        ".png": "image/png",
                    }.get(target.suffix, "application/octet-stream")
                )
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:
                """Keep the console quiet; the page is the UI."""

        return Handler


def _run(r: Any) -> dict[str, Any]:
    return {k: getattr(r, k) for k in r.__dataclass_fields__}


def _attempt(a: Any) -> dict[str, Any]:
    return {k: getattr(a, k) for k in a.__dataclass_fields__}


def serve(harness: Harness[Any, Any, Any], *, port: int = 0) -> HarnessServer:
    """Start :class:`HarnessServer`; also available as ``harness.serve(port)``."""
    return HarnessServer(harness, port=port)


__all__ = ["EventHub", "HarnessServer", "serve"]
