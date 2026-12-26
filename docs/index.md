# pi2py

从 Python 调用 [pi](https://github.com/earendil-works/pi) 的 agent 核心（[`@earendil-works/pi-agent-core`](https://www.npmjs.com/package/@earendil-works/pi-agent-core)）。Python 侧只做门面，真正的 agent 循环跑在随 wheel 分发的 Node sidecar 进程里，两边用 JSONL 协议通信（内部机制见 [Sidecar 机制](sidecar.md)）。

`Agent` 对象就是一段对话：`await agent.prompt()` 发一轮、返回 `Reply`，并记住对话供下一轮使用；`agent.stream()` 产出流式 `AgentEvent`；不传 `process` 的 `Agent` 在每个事件循环内共用一个 sidecar。

## 安装

需要 Python ≥ 3.15 和 Node.js ≥ 22.19.0。首次调用时 pi2py 自动定位 Node，并把 sidecar 依赖安装到平台用户缓存目录（Linux 通常为 `~/.cache/pi2py/`，无需手动 `npm install`）。

```bash
uv sync            # 在本仓库里：按 uv.lock 重建 .venv
uv run pytest -q   # 测试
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

    # 流式：逐事件拿到增量
    async for event in agent.stream("讲个笑话"):
        print(event.delta, end="", flush=True)

    # 或者直接渲染到终端（rich：思考过程置灰，正文按 markdown 实时渲染）
    await agent.stream("讲个笑话").print()


asyncio.run(main())
```

自定义 provider（models.json 的条目格式）直接传字典：

```python
PROVIDER = {
    "id": "dianxian-note",
    "name": "Diandian Note Prev",
    "baseUrl": "https://example.com/v1",
    "api": "openai-completions",  # 或 anthropic-messages / openai-responses
    "apiKey": "ak_...",
    "compat": {
        "supportsStore": False,
        "supportsDeveloperRole": False,
        "supportsReasoningEffort": False,
        "maxTokensField": "max_tokens",
    },
    "models": [
        {
            "id": "dots3-note-prev",
            "name": "Dots3 Note Prev",
            "reasoning": True,
            "input": ["text"],
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            "contextWindow": 128000,
            "maxTokens": 16384,
        }
    ],
}

agent = Agent(model="dots3-note-prev", provider=PROVIDER)  # 已指定 provider，model 写裸 id
```

## 能做什么

| 需求 | 入口 | 文档 |
| --- | --- | --- |
| 单次调用、流式事件、结构化输出、多轮会话、steer / continue、超时控制 | `Agent`（asyncio） | [Agent 用法](agent.md) |
| 让模型调用你自己的工具（数据库、浏览器……） | `Agent(mcp_servers=[...])` | [工具：MCP](tools-mcp.md) |
| 按需加载的专门指令 | `Agent(skills=[...])` | [Skills](skills.md) |
| 把多个 AI 节点与函数节点编成图，带缓存与会话 | `pi2py.harness.Harness` | [Harness](harness.md) |
| 把这些用对：生命周期、配置、对话、工具、超时、部署 | — | [最佳实践](best-practices.md) |
| 模型从哪来、provider 字段、`provider/model` 解析 | — | [模型配置](models.md) |
| 已经出错了：按症状查原因与处理办法 | — | [故障排查](troubleshooting.md) |
| 不调真实模型测试你的 agent 程序 | — | [测试](testing.md) |
| sidecar 如何启动、协议、故障处理 | — | [Sidecar 机制](sidecar.md) |

## 构建文档

```bash
uv sync --group docs
uv run --group docs mkdocs serve   # 本地预览
uv run --group docs mkdocs build   # 静态站点输出到 site/
```
