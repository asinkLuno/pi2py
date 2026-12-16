"""Built-in audit logging: ``Agent(audit_dir=..., name=...)``.

Every ``prompt()`` writes one summary JSONL entry — input,
output, aggregated usage, or the error — to
``<audit_dir>/<name>-<timestamp>.jsonl``. No wrapper, no logger
dependency: call ``await agent.prompt()`` directly and the files appear. The
directory is created if missing; failures are logged and re-raised; an
unwritable audit dir never loses a finished model call (stderr
complaint instead).
"""

import asyncio
import sys
from pathlib import Path

from _provider import MODEL, PROVIDER

from pi2py import Agent, McpServer

# The repo's test MCP server (an `add` tool); point this at your own.
TEST_MCP_SERVER = str(Path(__file__).resolve().parent.parent / "tests" / "mcp_server.py")


async def main() -> None:
    agent = Agent(
        model=MODEL,
        provider=PROVIDER,
        instructions=["Answer in Chinese.", "Keep it to one sentence."],
        name="compute",
        audit_dir="logs",
        mcp_servers=[McpServer(command=sys.executable, args=[TEST_MCP_SERVER])],
    )
    await agent.prompt("用一句话解释什么是 JSONL 协议")
    result = await agent.prompt("用 add 工具算 123 + 459")
    print("usage:", result.usage)
    print("\nlog files:")
    for f in sorted(Path("logs").glob("compute-*.jsonl")):  # noqa: ASYNC240
        print(" ", f)


if __name__ == "__main__":
    asyncio.run(main())
