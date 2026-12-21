# 工具：内联

让模型调用你自己进程里的 Python 函数——数据库查询、内部 API、浏览器操作……——不用起 MCP server：把函数直接交给 `Agent(tools=[...])`，pi2py 把它包装成 pi 的工具，模型调用时经 sidecar 反向回到你的进程执行，结果再回到对话里。

```mermaid
flowchart LR
    subgraph PY["Python 业务进程"]
        A["def add(a, b) -> int"]
    end
    subgraph SC["sidecar（Node）"]
        B["AgentTool"]
        C["pi-agent-core Agent"]
        B --> C
    end
    A <-->|"tool_call / response<br/>(JSONL 管道)"| B
```

## 定义工具

工具就是普通函数（同步或 `async def` 都可以）：

- 名字取函数名，描述取 docstring——写给模型看，说清什么时候用；
- 参数类型注解生成 JSON Schema，模型给的参数经 pydantic 校验后再传给函数；
- 没有默认值的参数是必填；没有注解的参数类型不限（schema 为 `{}`）。

```python
import asyncio

from pi2py import Agent


def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


async def main() -> None:
    agent = Agent(model="provider/model", tools=[add])
    print(await agent.prompt("2 加 3 等于几？"))


asyncio.run(main())
```

## 结果与错误

函数的返回值就是工具结果：字符串原样交给模型，`None` 作为 `OK`，其它类型 JSON 序列化。

函数抛出的任何异常不会中断 run——模型看到的是 `RuntimeError: kaput` 这样的文本，可以据此重试或换路径。进程内工具的失败是模型的事，不是调用方的事。

## 何时用 MCP

内联工具跑在你的进程里，所以适合能直接 import 到的函数。跨进程、跨语言、需要单独权限隔离的工具，用 [MCP](tools-mcp.md)：pi2py 让 sidecar 连上你自己的 MCP server，对模型来说两者没有区别。
