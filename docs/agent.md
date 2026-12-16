# Agent 用法

`Agent` 是同步门面，`AsyncAgent` 是同构的 asyncio 版本——构造参数相同，方法变成协程。两者都把调用翻译成 sidecar 的 `agent.run` 命令（见 [Sidecar 机制](sidecar.md)）。

```python
from pi2py import Agent, AsyncAgent

agent = Agent(model="provider/model", instructions="…", ...)
with agent:                       # 可选：退出 with 时关闭自己启动的 sidecar
    result = agent.run("你好")

async with AsyncAgent(model="provider/model") as agent:
    result = await agent.run("你好")
    async for event in agent.stream("你好"):
        print(event.delta, end="", flush=True)
```

## 指定模型

`model` 是 `provider/model`；只有一个 provider 提供该模型时也可以只写 `model`。provider 有三种来源：

| 写法 | 含义 |
| --- | --- |
| `Agent(model="dianxian-note/dots3-note-prev")` | 从 pi 自己的 `~/.pi/agent/models.json` 里找 provider（`ModelRegistry.default()`） |
| `Agent(model=..., provider={...})` | 内联一个 provider，字典或 `Provider` 都行，字段与 models.json 的自定义条目同构（`baseUrl` / `api_key` 两种拼法都接受；`${VAR}` 会从环境变量展开，变量不存在则报错） |
| `Agent(model=..., registry=ModelRegistry({...}))` | 多个 provider 一起注册；`ModelRegistry.from_pi_config(path)` 可以读别的 models.json |

找不到 provider、或裸模型名对应多个 provider 时抛 `ModelResolutionError`。按会话路由的 provider（如 opencode-go）加一行 `"sessionHeader": "x-opencode-session"`，sidecar 会把 `session_id` 放进这个请求头。

## 三种调用方式

```python
result = agent.run("你好")                # 跑完返回 RunOutput
for event in agent.stream("你好"): ...    # 边跑边产出 RunEvent
agent.print_response("你好")              # rich 渲染到终端：思考置灰、正文按 markdown 实时刷新
```

- `RunOutput`：`content`（最后的 assistant 文本）、`usage`（输入 / 输出 / 缓存 / 推理 token 与费用，`usage.as_dict()`）、`messages`（完整 transcript）、`new_messages`（本次运行的增量）、`elapsed_ms`、`events`、`structured_output`。
- `RunStream` 是 `RunEvent` 的迭代器；迭代结束后 `.output` 就是结果，`.drain()` 丢弃剩余事件直接拿结果。即使提前退出循环，sidecar 那边的 run 仍会跑完。
- `RunEvent`：`type`（pi-agent-core 的事件名，如 `message_update`、`message_end`、工具调用）和 `raw`（原始事件），便捷属性 `.delta`（正文增量）、`.thinking_delta`（思考增量）、`.message`（`message_end` 时的完整消息）、`.content`。
- 模型或 provider 出错时抛 `RunError`。

## 结构化输出

```python
from pydantic import BaseModel

class Summary(BaseModel):
    title: str
    points: list[str]

result = agent.run("总结这段文字", output_schema=Summary)
result.structured_output.title
```

pi 没有 schema 模式，pi2py 把 JSON Schema 写进 system prompt，回复在 Python 侧解析并校验；解析或校验失败会把错误喂回模型重试，最多 `structured_retries` 次（默认 2），仍失败抛 `StructuredOutputError`。

## 多轮会话

默认每次 `run` 都新建 agent、跑完即弃，上下文需要自己拼。要跨 run 记住上下文，用 `agent.session(id)` 拿一个常驻会话：

```python
chat = agent.session("conv-123")          # 同一 id 复用 sidecar 里的 agent 与 transcript

chat.run("记住：我喜欢蓝色")               # RunOutput.new_messages 只有本轮新增
chat.run("我最喜欢什么颜色？")             # 记得上一轮

# steer：run 进行中从另一个线程注入指示，不打断当前 run，下一次模型请求时生效
import threading
thread = threading.Thread(target=lambda: chat.run("写一篇长文"))
thread.start()
chat.steer("顺便注意性能")                 # follow_up=True 则等本轮结束后再投递
thread.join()

chat.continue_()                          # 不加新输入，让会话继续下一轮：
                                          # 投递排队的 steer / follow-up，或从被打断的消息续生成
chat.clear()                              # 丢弃会话；换一个 id 就是新会话
```

- `Session` 有 `run` / `stream` / `steer` / `continue_` / `clear`，`AsyncSession` 同构（方法是协程）。
- sidecar 为每个 session 保留 agent 与 transcript（LRU，上限 16 个，超出的最久未用的会被静默丢弃）。
- 同一 session 的 run 串行执行；不同 session 或无 session 的 run 在同一个 sidecar 里并发。

## 构造参数一览

| 参数 | 作用 |
| --- | --- |
| `instructions` | system prompt，字符串或字符串列表 |
| `thinking_level` | `off` / `minimal` / `low` / `medium` / `high` / `xhigh` / `max` |
| `run_timeout` | 单次 run 的秒数上限：超时后 sidecar 先中止本次 run 再以 `RunError` 结束，卡死的流不会永远阻塞调用方 |
| `structured_retries` | 结构化输出解析失败后的重试次数 |
| `skills` / `include_default_skills` | [Skills](skills.md) |
| `mcp_servers` | [工具：MCP](tools-mcp.md) |
| `name` + `audit_dir` | 每次运行写一条审计记录到 `<audit_dir>/<name>-<时间戳>-<id>.jsonl`（输入、输出、用量或错误） |
| `process` | 共享一个已启动的 `PiProcess` / `AsyncPiProcess`；不传则每个 agent 独占一个 sidecar 进程 |

`run_skill(skill, input, output_schema=...)` 是单次运行的显式入口：把某个 SKILL.md 的正文强制注入本次运行，后续 `run` 不受影响（见 [Skills](skills.md)）。

## 运行环境

| 环境变量 | 作用 |
| --- | --- |
| `PI2PY_NODE` | 钉死 Node.js 可执行文件路径；设了就不再搜索 |
| `PI2PY_SIDECAR_DIR` | 覆盖 sidecar 安装目录（默认 `~/.cache/pi2py/sidecar-<hash>/`） |

## 异常

| 异常 | 场景 |
| --- | --- |
| `ModelResolutionError` | 找不到提供该模型的 provider，或裸模型名有歧义 |
| `StructuredOutputError` | 结构化输出重试后仍不符合 schema |
| `RunError` | sidecar 拒绝了运行，或模型 / provider 报错 |
| `NodeNotFoundError` | 找不到 Node.js ≥ 22.19.0 |
| `SidecarInstallError` | sidecar 依赖安装失败或超时 |
| `SidecarTimeout` | 请求超时未收到响应 |
| `PiProcessError` | sidecar 未启动、崩溃、启动超时或协议不匹配 |
