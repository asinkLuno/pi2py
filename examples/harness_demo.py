"""Harness demo: a function node and two AI nodes in one graph, recorded to SQLite.

Every node's inputs, state, output, model and usage land in ``harness-demo.db``;
the second half replays only the last node and shows the lineage.
"""

import asyncio
from pathlib import Path

from _provider import MODEL, PROVIDER
from pydantic import BaseModel

from pi2py.harness import Harness, HarnessSettings, NodeContext

DB = Path(__file__).resolve().parent / "harness-demo.db"


class State(BaseModel):
    topic: str = ""


async def main() -> None:
    settings = HarnessSettings(db_path=DB, provider=PROVIDER)
    async with Harness(state_type=State, output_type=str, name="demo", settings=settings) as h:

        @h.step
        def collect(ctx: NodeContext[State]) -> str:
            facts = f"three facts about {ctx.state.topic}"
            ctx.artifact("facts.txt", facts, media_type="text/plain")
            return facts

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

        first = await h.run(state=State(topic="graph databases"))
        print("run", first.run_id, "->", first.output)
        for a in h.attempts(first.run_id):
            print(f"  #{a.seq} {a.node_id:<8} {a.status:<9} usage={a.usage}")

        # A child run that reuses collect and draft, then redoes polish on the recorded state.
        second = await h.rerun(first.run_id, from_node="polish", set_model={"polish": MODEL})
        print("rerun", second.run_id, "->", second.output)
        for a in h.lineage(second.run_id):
            print(f"  #{a.seq} {a.node_id:<8} {a.status:<9} run={a.run_id}")


if __name__ == "__main__":
    asyncio.run(main())
