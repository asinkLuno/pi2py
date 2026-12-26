# CLI：与 cyclopts 集成

下游用 [cyclopts](https://cyclopts.readthedocs.io/) 做命令行时，不需要任何桥接层：cyclopts 负责解析参数和打印帮助，pi2py 负责跑 agent 和渲染输出，两边都依赖 rich，共用同一个 `rich.console.Console` 就够了。

## 一个 Console，两边共用

pi2py 所有往终端输出的入口都接受 `console`，不传时各自新建一个 `Console()` 写到 stdout；cyclopts 的 `App` 也有 `console`（帮助、运行期解析错误）和 `error_console` 两个参数。在 CLI 里只建一个 `Console`，传给两边：

```python
import sys

from cyclopts import App
from rich.console import Console
from rich.text import Text

from pi2py import Agent, Pi2pyError

console = Console()
app = App(name="ask", help="向 pi agent 提问。", console=console, error_console=console)


@app.command
async def chat(
    prompt: str,
    *,
    model: str = "dianxian-note/dots3-note-prev",
    markdown: bool = True,
) -> None:
    """跑一轮对话，把回复实时渲染到终端。"""
    agent = Agent(model=model)
    await agent.stream(prompt).print(console=console, markdown=markdown)


if __name__ == "__main__":
    try:
        app()
    except Pi2pyError as exc:
        console.print(Text(f"✗ {exc}", style="bold red"))
        sys.exit(1)
```

接受 `console` 的 pi2py 入口：

| 入口 | 说明 |
| --- | --- |
| `EventStream.print(console=...)` | 渲染一轮流式输出（思考、正文、工具调用），返回 `Reply` |
| `RunPrinter(console=...)` | 上面那个方法背后的渲染器，想自己消费事件时用 |
| `Harness.run(verbose=True, console=...)` | 图编排时打印每个节点的进度 |
| `HarnessPrinter(console=...)` | 上面那个参数背后的打印器 |

不共用也能跑——两边默认都写 stdout——但一旦你为了重定向、测试或统一主题而给 cyclopts 换了 console，pi2py 的输出不会跟着走。

`cyclopts` 会直接执行 `async def` 命令，所以命令函数里可以直接 `await`，不用自己 `asyncio.run`。

## 错误处理

两类错误走不同的路：

- **参数解析错误**（缺参数、未知选项）：cyclopts 自己处理，打印到 `error_console` 后以退出码 2 结束。
- **运行期错误**：pi2py 抛出的异常都属于 `Pi2pyError`（`AgentError`、`SidecarTimeout`、`SidecarInstallError`、`NodeNotFoundError`、`ModelResolutionError`……），cyclopts 不处理它们，原样从 `app()` 抛出。像上面那样在入口处 `except Pi2pyError`，打印一行后以非零退出码结束，用户看到的就不是一段 traceback。

`Pi2pyError.retryable` 标明这类错误重试是否有意义，详见 [故障排查](troubleshooting.md)。

## 非交互输出

`print()` 检测到 stdout 不是终端（管道、重定向到文件）时，自动跳过实时刷新区域，只打印工具调用行和最终回复。管道里要拿干净的纯文本，关掉 markdown 渲染（`--no-markdown`，即 `markdown=False`）或者干脆不渲染、直接输出回复正文：

```python
@app.command
async def ask(prompt: str, *, model: str = "dianxian-note/dots3-note-prev") -> None:
    """只输出回复正文，适合管道。"""
    reply = await Agent(model=model).prompt(prompt)
    console.print(reply.content, soft_wrap=True)
```

## Harness

图编排的进度输出同样接到这个 console 上：

```python
run = await harness.run(verbose=True, console=console)
```

`verbose=False`（默认）时什么都不打印，`console` 不用传。Harness 的用法见 [Harness：图编排](harness.md)。

## 测试

把 `Console(file=io.StringIO())` 传给 `app` 和 pi2py，帮助信息、报错和 agent 输出就都进了一个可以断言的字符串；agent 本身按 [测试](testing.md) 里的桩进程或假模型端点替换掉。调用时传参数列表而不是读 `sys.argv`：

```python
app(["chat", "你好", "--no-markdown"])
```

参数解析失败时 `app([...])` 抛 `SystemExit(2)`，命令正常返回时抛 `SystemExit(0)`，用 `pytest.raises(SystemExit)` 断言退出码即可。
