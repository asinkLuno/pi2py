"""Harness demo: a function node and two AI nodes in one graph, with a file cache.

The first run executes every node and saves their outputs; running the same
state again skips all three, a new topic re-executes them.
"""

import asyncio
import json
from pathlib import Path
from typing import Any

from _provider import MODEL, PROVIDER
from pydantic import BaseModel

from pi2py.harness import Cache, Harness, HarnessSettings, NodeContext, NodeKey


class State(BaseModel):
    topic: str = ""


class FileCache:
    """One JSON file per node key under a directory."""

    def __init__(self, dir: Path) -> None:
        self.dir = dir

    def path(self, key: NodeKey) -> Path:
        return self.dir / f"{key.digest}.json"

    def load(self, key: NodeKey) -> Any:
        path = self.path(key)
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def save(self, key: NodeKey, output: Any) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path(key).write_text(json.dumps(output), encoding="utf-8")


cache: Cache = FileCache(Path(__file__).resolve().parent / ".harness-cache")


async def main() -> None:
    settings = HarnessSettings(provider=PROVIDER)
    async with Harness(
        state_type=State, output_type=str, name="demo", settings=settings, cache=cache
    ) as h:

        @h.step
        def collect(ctx: NodeContext[State]) -> str:
            return f"three facts about {ctx.state.topic}"

        draft = h.ai(
            "draft", "Write two sentences about {state.topic}, using: {inputs}", model=MODEL
        )
        polish = h.ai("polish", "Tighten this text:\n{inputs}", model=MODEL, thinking_level="low")
        h.add(
            h.edge_from(h.start_node).to(collect),
            h.edge_from(collect).to(draft),
            h.edge_from(draft).to(polish),
            h.edge_from(polish).to(h.end_node),
        )

        for topic in ("graph databases", "graph databases", "vector databases"):
            run = await h.run(state=State(topic=topic), verbose=True)
            print(f"run {run.id} ({topic}) -> {run.output}")
            for a in run.attempts:
                print(f"  #{a.seq} {a.node_id:<8} {a.status:<9} usage={a.usage}")


if __name__ == "__main__":
    asyncio.run(main())
