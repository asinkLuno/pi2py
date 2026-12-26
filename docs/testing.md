# 测试

pi2py 程序有三层可能出错：你的代码、pi2py 与 sidecar 的配合、模型服务端。对应地有三种测法，由快到慢、由假到真。共同原则：**测试里不要调用真实模型**，把真实模型留给手动验证。测试跑通后线上仍然出错，看 [故障排查](troubleshooting.md)。

| 层次 | 替换掉什么 | 需要 Node | 适合测什么 |
| --- | --- | --- | --- |
| 桩进程 | 整个 sidecar | 否 | 你的提示词拼装、工具函数、对话流程、错误处理分支 |
| 假模型端点 | 模型服务端 | 是 | pi2py 与 sidecar 的真实链路：流式事件、工具调用回路、结构化重试 |
| 真实模型 | 无 | 是 | 上线前手动跑一次 |

## 桩进程：不碰 sidecar

`Agent(process=...)` 接受任何满足 `ProcessHandle` 协议的对象：`request(command, payload, *, timeout, on_event)`、`close()`、`bind_tools(scope, tools)`。最小实现是一个按序回放的桩：

```python
from collections.abc import Mapping
from typing import Any

PROVIDER = {"id": "acme", "baseUrl": "https://acme.test/v1", "apiKey": "k", "models": [{"id": "m"}]}


class StubProcess:
    """Replays canned text replies and records every request."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.requests: list[tuple[str, dict[str, Any]]] = []

    def bind_tools(self, scope: str, tools: Any) -> None: ...

    async def request(
        self,
        command: str,
        payload: Mapping[str, object] | None = None,
        *,
        timeout: float | None = None,
        on_event: Any = None,
    ) -> dict[str, Any]:
        payload = dict(payload or {})
        self.requests.append((command, payload))
        text = self.replies.pop(0)
        new = [{"role": "assistant", "content": [{"type": "text", "text": text}]}]
        if on_event is not None:
            on_event(
                {
                    "kind": "agent",
                    "event": {
                        "type": "message_update",
                        "assistantMessageEvent": {"type": "text_delta", "delta": text},
                    },
                }
            )
        return {
            "content": text,
            "messages": [*payload.get("messages", []), *new],
            "newMessages": new,
        }

    async def close(self) -> None: ...
```

用它构造 `Agent`，然后像用户那样调用并断言：

```python
from pi2py import Agent


async def test_prompt_sends_instructions_and_history() -> None:
    proc = StubProcess(["你好！", "再见"])
    agent = Agent(model="m", provider=PROVIDER, instructions="用中文回答", process=proc)

    reply = await agent.prompt("hi")
    assert reply.content == "你好！"
    await agent.prompt("bye")

    first, second = (p for _, p in proc.requests)
    assert first["messages"] == []  # 第一轮没有历史
    assert second["messages"] == reply.messages  # 第二轮带上第一轮的完整对话
```

- `payload` 就是发给 sidecar 的命令载荷：`input`、`messages`、`instructions`、`skills`、`tools`、`mcpServers`、`thinkingLevel`、`maxTokens`、`timeoutSeconds` 等，可以直接断言"模型会收到什么"。
- 要模拟失败，让 `request` 抛 `SidecarCommandError("provider returned status 429: ...")`：`Agent` 会把它包装成带 `status_code` / `retryable` 的 `AgentError`。
- 工具函数是普通 Python 函数，直接单元测试；要测"模型调用工具→结果回传"的回路，用下面的假端点。
- `Harness(process=proc)` 同样接受桩进程。

## 假模型端点：走真实 sidecar

桩进程绕过了 sidecar，所以测不到流式事件解析、工具调用回路、结构化输出重试这些真正由 sidecar 完成的逻辑。做法是起一个本地的 OpenAI 兼容 SSE 端点，按脚本回放 chunk，再让 `Agent` 通过真实 sidecar 连它：

```python
fake = FakeOpenAI(script)  # script(body) -> 该次请求要回放的 chunk 列表
agent = Agent(model="fake-model", provider=fake.provider())
```

- `FakeOpenAI` 是 `ThreadingHTTPServer` 上几十行代码：记录每个请求体到 `fake.requests`，把 `script(body)` 返回的 chunk 按 `data: {...}\n\n` 写回，最后发 `data: [DONE]`。
- `fake.provider()` 返回指向它的 models.json 条目（`baseUrl` 是 `http://127.0.0.1:<port>`，模型 id `fake-model`）。
- 回放一次工具调用：先发一个带 `tool_calls` 的 chunk（`finish_reason` 为 `"tool_calls"`），再发包含工具结果的请求对应的文本 chunk；`fake.requests[1]["messages"]` 里 `role == "tool"` 的消息就是 pi2py 回传的工具结果，可以据此断言。
- 这个类目前只在 pi2py 仓库的 `tests/conftest.py` 里，没有随包发布；把它复制到你的测试目录即可。

测试会真正启动 sidecar，所以：

- 在会话级 fixture 里把 `PI2PY_SIDECAR_DIR` 指向临时目录，避免污染用户缓存，也让测试在干净机器上可重复：

  ```python
  @pytest.fixture(scope="session", autouse=True)
  def sidecar_env(tmp_path_factory: pytest.TempPathFactory) -> None:
      os.environ["PI2PY_SIDECAR_DIR"] = str(tmp_path_factory.mktemp("sidecar"))
  ```

- 首次运行仍会 `npm ci`，耗时与网络有关；CI 里把它放进缓存。

- `pytest-asyncio` 设 `asyncio_mode = "auto"`，测试函数直接写 `async def`。

## 真实模型：手动验证

上线前用真实 provider 跑一遍关键路径即可。pi2py 仓库的做法是用环境变量门控，没设就跳过：

```python
@pytest.mark.skipif(not os.environ.get("PI2PY_TEST_API_KEY"), reason="no live key")
async def test_live_roundtrip() -> None: ...
```

## 测试什么

- **提示词与上下文**：断言 `payload["messages"]` / `payload["instructions"]`，确认你的 instructions、skills 和历史确实送达。
- **错误分支**：429 可重试、401 不可重试、`run_timeout` 到期、结构化输出重试耗尽（`StructuredOutputError`）——每种都让桩抛对应的异常，断言你的重试 / 降级逻辑。
- **提前取消**：`async with agent.stream(...) as s:` 里 `break`，断言 `agent.messages` 没有新增、轮锁已释放（紧接着的 `prompt` 不会被卡住）。
- **工具**：同步工具的纯逻辑直接测；需要阻塞的工具确保已改为 `async` + `to_thread`，否则在测试里也会卡住整个事件循环。
