# pi2py

从 Python 调用 [pi](https://github.com/earendil-works/pi) 的 agent 核心（[@earendil-works/pi-agent-core](https://www.npmjs.com/package/@earendil-works/pi-agent-core)）。Python 侧只做门面，真正的 agent 循环跑在随 wheel 分发的 Node sidecar 进程里，两边用 JSONL 协议通信。

`Agent` 对象就是一段对话：`await agent.prompt()` 发一轮、返回 `Reply`，并记住对话供下一轮使用；`agent.stream()` 产出流式 `AgentEvent`；不传 `process` 的 `Agent` 在每个事件循环内共用一个 sidecar。

## 安装

需要 Python ≥ 3.15 和 Node.js ≥ 22.19.0。首次调用时 pi2py 自动定位 Node，并把 sidecar 依赖安装到平台用户缓存目录（Linux 通常为 `~/.cache/pi2py/`）。

```bash
uv sync            # 在本仓库里：按 uv.lock 重建 .venv
```

## 快速开始

```python
import asyncio

from pi2py import Agent

# 模型来自 pi 自己的 ~/.pi/agent/models.json；也可以用 provider=... 内联一个 provider
agent = Agent(model="dianxian-note/dots3-note-prev", instructions="用中文回答。")


async def main() -> None:
    reply = await agent.prompt("你好")
    print(reply.content)

    async for event in agent.stream("讲个笑话"):  # 流式
        print(event.delta, end="", flush=True)

    await agent.stream("讲个笑话").print()  # rich 渲染到终端


asyncio.run(main())
```

## 能做什么

| 需求 | 入口 | 文档 |
| --- | --- | --- |
| 多轮对话、流式事件、结构化输出、steer / continue、超时控制 | `Agent`（asyncio） | [Agent 用法](docs/agent.md) |
| 让模型调用你写的 Python 函数 | `Agent(tools=[...])` | [工具：内联](docs/tools.md) |
| 让模型调用你自己的工具（数据库、浏览器……） | `Agent(mcp_servers=[...])` | [工具：MCP](docs/tools-mcp.md) |
| 加载 pi 扩展插件（默认加载已安装的 `billion-context`、`pi-hashline-edit-pro`，也可加 `@ff-labs/pi-fff`） | `Agent(extensions=[...])` | [扩展](docs/extensions.md) |
| 按需加载的专门指令 | `Agent(skills=[...])` | [Skills](docs/skills.md) |
| 把多个 AI 节点与函数节点编成图，带本地可视化 UI 和节点缓存 | `pi2py.harness.Harness` | [Harness](docs/harness.md) |
| sidecar 如何启动、协议、故障处理 | — | [Sidecar 机制](docs/sidecar.md) |

## 开发

```bash
uv sync                              # 安装（按 uv.lock 重建 .venv，含 dev 组）
uv run pytest -q                     # 测试
uv run ty check                      # 类型检查
uv run ruff check .                  # lint（配置见 pyproject.toml [tool.ruff]）
uv sync --group docs                 # 文档工具
uv run --group docs mkdocs serve     # 本地文档（mkdocs.yml）
```
