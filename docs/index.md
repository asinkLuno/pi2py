# pi2py

从 Python 同步调用 [pi](https://github.com/earendil-works/pi) 的 agent 核心（`@earendil-works/pi-agent-core`）的桥接库。API 风格仿 [agno](https://github.com/agno-agi/agno)：`Agent.run()` 返回 `RunOutput`，`run(stream=True)` 产出流式 `RunEvent`，`print_response()` 用 rich 渲染到终端；工具调用（数据库等业务函数）经 MCP 接入，见[工具调用（MCP）](tools-mcp.md)。

## 快速开始

```python
from pi2py import Agent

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

# 需要按会话路由的 provider（如 opencode-go）再加一行 "sessionHeader": "x-opencode-session"，
# 它会把 session_id 放进这个请求头。

agent = Agent(model="dots3-note-prev", provider=PROVIDER, instructions="用中文回答。")
result = agent.run("你好")
print(result.content)

# 或者流式渲染到终端（rich：dim 思考 + Live markdown）
agent.print_response("你好")

# 或者自己消费事件流
for event in agent.run("你好", stream=True):
    print(event.delta, end="", flush=True)
```

## 多轮会话 / 超时 / 工具前缀

```python
from pi2py import Agent, McpServer

agent = Agent(
    model="dots3-note-prev",
    provider=PROVIDER,
    session_id="conv-123",       # 常驻会话：sidecar 保留 agent 与 transcript，
    persist_session=True,        #   后续 run 续同一上下文（LRU 上限 16 个会话）
    run_timeout=120.0,           # 看门狗：单次 run 超过 120s 自动 abort 报错，
                                 #   不再需要外部 kill
    mcp_servers=[
        McpServer(command="git-mcp", tool_prefix="git"),  # 工具名加前缀（git_status），
    ],                                                     #   消除跨 server 重名冲突
)
result = agent.run("记住：我喜欢蓝色")   # result.new_messages 只有本轮新增
agent.run("我最喜欢什么颜色？")          # 同一 session，记得上一轮
agent.clear_session()                    # 主动丢弃该会话（也可换 session_id 开新的）
```


## 中途转向 / 续跑

常驻 session 还支持 pi 的两个原生运行时操作（都需要 `session_id` + `persist_session=True`）：

```python
import threading

# steer：run 进行中从另一个线程注入补充指示，不打断当前 run，
# 文本在下一次模型请求时作为 user 消息生效
thread = threading.Thread(target=lambda: agent.run("长任务"))
thread.start()
agent.steer("顺便注意性能")            # follow_up=True 则等本轮结束后才投递
thread.join()

# continue_run：不开新话题，让会话继续——投递排队的 follow-up/steering，
# 或从被打断（abort/出错）后未得到回答的 user 消息续生成
resumed = agent.continue_run()
```

## asyncio 版

同步门面之外还有完整的异步栈：`AsyncPiProcess`（asyncio 传输）与 `AsyncAgent`（同构门面，方法是协程、`run(stream=True)` 是 async generator）：

```python
from pi2py import AsyncAgent

async with AsyncAgent(model="dots3-note-prev", provider=PROVIDER) as agent:
    result = await agent.run("你好")
    async for event in agent.run("你好", stream=True):
        print(event.delta, end="", flush=True)
```

sidecar 会并发执行互不依赖的 run（不同 session 或无 session），同一 session 的 run
仍按顺序执行，事件按请求 id 路由不会串流。

`provider` 是 models.json 格式的自定义 provider 条目（与 pi 自己的配置同构）。首次调用会自动定位 Node.js 并安装 sidecar 依赖——这一步做了什么，见 [Sidecar 机制](sidecar.md)。

## 文档

- [Sidecar 机制](sidecar.md) — 架构总览、首次安装、Node 发现、JSONL 协议与生命周期
- [工具调用（MCP）](tools-mcp.md) — 为什么不做反向 RPC、MCP 路线架构、agno 迁移映射
- [Skills](skills.md) — pi 原生 skill 发现、`<available_skills>` 提示块、`read_skill` 工具、与 pi 的差异
- [流程编排（pydantic-graph）](flow.md) — 节点=一次 pi 调用、边=返回注解、Mermaid 静态可视化
- [框架 API 速查](framework-api.md) — 配置两层合并、JSONL Session、CLI

## 构建文档

```bash
uv sync --group docs
uv run mkdocs serve
```
