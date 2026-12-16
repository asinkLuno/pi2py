"""Harness demo: a function node and two AI nodes in one graph."""

import asyncio

from _provider import MODEL, PROVIDER
from pydantic import BaseModel

from pi2py.harness import Harness, HarnessSettings, NodeContext


class State(BaseModel):
    topic: str = ""


async def main() -> None:
    settings = HarnessSettings(provider=PROVIDER)
    async with Harness(state_type=State, output_type=str, name="demo", settings=settings) as h:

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

        run = await h.run(state=State(topic="graph databases"))
        print("run", run.id, "->", run.output)
        for a in run.attempts:
            print(f"  #{a.seq} {a.node_id:<8} {a.status:<9} usage={a.usage}")


if __name__ == "__main__":
    asyncio.run(main())
