"""A pi-agent flow: planner -> coder -> reviewer, looping until approved.

Nodes are plain pydantic-graph ``BaseNode`` subclasses: the edge is written
as the return annotation of ``run`` (``-> Code | End[str]``), so the graph is
the code — ``flow.render()`` prints the Mermaid view of exactly those hints.

Without ``PI2PY_TEST_API_KEY`` the script only prints the diagram: wiring and
visualisation need no model call.
"""

from __future__ import annotations

import sys

from _provider import MODEL, PROVIDER
from pydantic import BaseModel
from pydantic_graph import BaseNode, End

from pi2py.config import NodeConfig
from pi2py.flow import Flow, PiDeps, ask

MAX_ROUNDS = 2
"""A reviewer that never approves would otherwise loop forever."""


class Draft(BaseModel):
    """Flow state: one mutable model threaded through every node."""

    task: str
    plan: str = ""
    code: str = ""
    review: str = ""
    rounds: int = 0


class Plan(BaseNode[Draft, PiDeps, str]):
    """architect: 拆任务，出实现方案"""

    async def run(self, ctx) -> Code:
        ctx.state.plan = ask(
            ctx,
            f"任务：{ctx.state.task}\n给出 3 步以内的实现方案。",
            instructions="你是架构师。只输出方案，不写代码。",
            name="plan",
        ).content
        return Code()


class Code(BaseNode[Draft, PiDeps, str]):
    """coder: 按方案写代码"""

    async def run(self, ctx) -> Review:
        rejection = (
            f"\n上一版被退回，理由：{ctx.state.review}" if ctx.state.review else ""
        )
        ctx.state.code = ask(
            ctx,
            f"方案：{ctx.state.plan}{rejection}\n写出完整实现，单文件。",
            instructions="你是 Python 工程师。只输出代码，不解释。",
            name="code",
        ).content
        return Review()


class Review(BaseNode[Draft, PiDeps, str]):
    """reviewer: 通过则结束，否则打回 coder"""

    async def run(self, ctx) -> Code | End[str]:
        ctx.state.rounds += 1
        ctx.state.review = ask(
            ctx,
            f"代码：\n{ctx.state.code}\n"
            "第一行只写 APPROVED 或 REJECTED，其后一句话说明理由。",
            instructions="你是严格的代码审阅者。",
            name="review",
        ).content
        approved = ctx.state.review.lstrip().upper().startswith("APPROVED")
        if approved or ctx.state.rounds >= MAX_ROUNDS:
            return End(ctx.state.code)
        return Code()


def main() -> None:
    flow = Flow(state_type=Draft, output_type=str, name="plan-code-review").add(
        Plan, Code, Review
    )
    print("```mermaid")
    print(flow.render().strip())
    print("```\n")

    if not PROVIDER["apiKey"]:
        print("set PI2PY_TEST_API_KEY to run the flow", file=sys.stderr)
        return

    state = Draft(task="写一个把 JSONL 日志按天切分的函数")
    deps = PiDeps(
        model=MODEL,
        provider=PROVIDER,
        node_configs={
            "plan": NodeConfig(thinking_level="high"),
            "review": NodeConfig(model=MODEL, thinking_level="low"),
        },
        session_dir="logs/sessions",
    )
    code = flow.run(state, deps=deps)

    print(f"rounds: {state.rounds}")
    print(code)


if __name__ == "__main__":
    main()
