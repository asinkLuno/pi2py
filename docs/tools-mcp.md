# 工具：MCP

让模型调用你自己的工具（数据库查询、浏览器操作、内部 API……）走 [MCP](https://modelcontextprotocol.io/)：工具由你自己的 MCP server 提供，pi2py 只负责让 sidecar 里的 agent 连上它。

```
Python 业务进程                          sidecar（Node）
┌──────────────────────┐                ┌─────────────────────────────┐
│ DB 连接池 + 工具函数   │    MCP stdio    │ MCP client ─→ AgentTool[]    │
│ FastMCP @mcp.tool()  │ ◄────────────► │        pi-agent-core Agent   │
└──────────────────────┘                └─────────────────────────────┘
```

pi2py 本身不依赖任何 MCP 包：server 是你的进程，pi2py 的 sidecar 用官方 `@modelcontextprotocol/sdk` 作为 client。

## 写一个 MCP server

stdio 模式（推荐，FastMCP 从函数签名和 docstring 生成 schema）：

```python
# mydb/mcp_server.py
from fastmcp import FastMCP

mcp = FastMCP("db")


@mcp.tool()
def query(sql: str) -> str:
    """Run a read-only SQL query."""
    ...  # 连接池闭包捕获，进程存活期复用


if __name__ == "__main__":
    mcp.run()  # stdio
```

## 接到 agent

```python
import sys
from pi2py import Agent, McpServer

agent = Agent(
    model="provider/model",
    mcp_servers=[McpServer(command=sys.executable, args=["-m", "mydb.mcp_server"])],
)
agent.prompt("库里有多少用户？")  # 模型自己调 query，看到结果后作答
```

`McpServer` 的字段：

| 字段 | 作用 |
| --- | --- |
| `command` / `args` / `env` | stdio 模式：启动 server 的命令。`env` 传了就是**整体替换**继承的环境（PATH、HOME 都会没有），只在真需要时传 |
| `url` | streamable HTTP 模式：`McpServer(url="https://...")`，与 `command` 二选一 |
| `tool_prefix` | 给该 server 的工具名加前缀（`git_status`），消除跨 server 重名冲突；不传时同名后注册的会遮蔽先注册的，sidecar 会在 stderr 打告警 |
| `tool_timeout` | 该 server 单次工具调用的秒数上限，不设则用 MCP SDK 默认的 60 秒；超时的调用被取消，作为报错结果回给模型 |

Harness 里同一个列表写在 `HarnessSettings.mcp_servers`（或 `pi2py.toml` 的 `[[mcp_servers]]`），`[nodes.<id>] mcp_servers` 可按节点替换，见 [Harness](harness.md)。

## 行为

- **连接时机**：`agent.run` 构造 agent 之前先连 server 并拉取工具列表；server 起不来时整条命令失败，不消耗模型调用。
- **工具映射**：MCP 的 `inputSchema` 直接作为工具参数 schema；`tools/call` 的文本和图片内容原样交给模型，其他类型转成字符串；MCP 的 `isError` 结果对模型可见（例如 SQL 失败），模型可以改写后重试。
- **连接复用**：同一个 sidecar 进程里，配置相同的 server 只连一次——多个 `Agent` 共享一个 `PiProcess` 时共用连接，server 进程（及其连接池）随 sidecar 存活。
- **生命周期**：sidecar 退出 → stdio 管道关闭 → server 子进程自行退出，不需要显式清理。

## 浏览器

pi2py 不绑定浏览器实现，按普通 MCP server 接入即可：

| server | 浏览器 |
| --- | --- |
| [`chrome-devtools-mcp`](https://github.com/ChromeDevTools/chrome-devtools-mcp) | Chrome |
| [`@playwright/mcp`](https://github.com/microsoft/playwright-mcp) | Chrome、Firefox（`--browser firefox`）等 |

保留登录状态靠固定的用户数据目录：`--user-data-dir` 指向一个固定目录，先用同一个目录手动打开一次浏览器完成登录（例如 `google-chrome --user-data-dir=/abs/path/browser-profile`），之后 agent 就带着这份登录状态工作。

```python
McpServer(
    command="npx",
    args=["-y", "chrome-devtools-mcp@latest", "--user-data-dir", "/abs/path/browser-profile"],
    tool_prefix="browser",
)
```

`--user-data-dir` 要用绝对路径。

## 为什么是 MCP

早期设想是 sidecar 为每个 Python 函数合成一个工具，经 JSONL 管道反向调用 Python。这需要重写传输层（`agent.run` 执行期间管道被占用，反向调用会死锁），而且协议只有 pi2py 自己用。MCP 是标准协议，Python 侧有 FastMCP、Node 侧有官方 SDK，业务工具不需要改动。

暂不支持：MCP resources / prompts、`outputSchema` 到 `structuredContent` 的映射、把普通 Python 函数自动包成 MCP server。
