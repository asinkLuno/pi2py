# Agent 用法

`Agent` 对象就是一段对话：`await prompt()` 发一轮、拿到回复，并把对话记住，下一轮自动带上。所有调用都是协程（`prompt()` / `steer()` / `continue_run()` / `reset()`），`stream()` 返回异步迭代器 `EventStream`。调用被翻译成 sidecar 的 `agent.run` / `agent.steer` / `agent.continue` / `session.clear` 命令（见 [Sidecar 机制](sidecar.md)）。

```python
import asyncio

from pi2py import Agent

agent = Agent(model="provider/model", instructions="…", ...)


async def main() -> None:
    await agent.prompt("记住：我喜欢蓝色")
    reply = await agent.prompt("我最喜欢什么颜色？")   # 记得上一轮

    async for event in agent.stream("你好"):
        print(event.delta, end="", flush=True)


asyncio.run(main())
```

不传 `process` 的 `Agent` 每个运行中的事件循环共用一个 sidecar，首次使用时启动、随事件循环关闭而结束。无需手动管理。

## 指定模型

`model` 是 `provider/model`；只有一个 provider 提供该模型时也可以只写 `model`。provider 有三种来源（字段与解析规则见 [模型配置](models.md)）：

| 写法 | 含义 |
| --- | --- |
| `Agent(model="dianxian-note/dots3-note-prev")` | 从 pi 自己的 `~/.pi/agent/models.json` 里找 provider（`ModelRegistry.default()`） |
| `Agent(model=..., provider={...})` | 内联一个 provider，`model` 写该 provider 内的裸 id，字典或 `Provider` 都行，字段与 models.json 的自定义条目同构（`baseUrl` / `api_key` 两种拼法都接受；`${VAR}` 会从环境变量展开，变量不存在则报错） |
| `Agent(model=..., registry=ModelRegistry({...}))` | 多个 provider 一起注册；`ModelRegistry.from_pi_config(path)` 可以读别的 models.json |

找不到 provider、或裸模型名对应多个 provider 时抛 `ModelResolutionError`。按会话路由的 provider（如 opencode-go）加一行 `"sessionHeader": "x-opencode-session"`，sidecar 会把 agent 的会话 id 放进这个请求头。

## 三种调用方式

```python
reply = await agent.prompt("你好")  # 跑完返回 Reply
async for event in agent.stream("你好"):
    ...  # 边跑边产出 AgentEvent
await agent.stream("你好").print()  # rich 渲染到终端：思考置灰、正文按 markdown 实时刷新
```

- `Reply`：`content`（最后的 assistant 文本）、`usage`（本轮的输入 / 输出 / 缓存 / 推理 token 与费用，`usage.as_dict()`）、`messages`（到本轮为止的完整对话，不含 system）、`new_messages`（本轮新增）、`elapsed_ms`、`events`（仅 stream）、`structured_output`。
- `EventStream` 是 `AgentEvent` 的异步迭代器；迭代结束后 `.output` 就是 `Reply`，`await stream.drain()` 丢弃剩余事件直接拿结果，`await stream.print()` 边渲染边拿结果。提前退出要用 `async with agent.stream(...) as stream:`：退出时取消在途的那一轮并释放轮锁，这一轮不会写入 `agent.messages`；想让它跑完就用 `drain()`。
- `AgentEvent`：`type`（pi-agent-core 的事件名，如 `message_update`、`message_end`、工具调用）和 `raw`（原始事件），便捷属性 `.delta`（正文增量）、`.thinking_delta`（思考增量）、`.message`（`message_end` 时的完整消息）、`.content`。
- sidecar 拒绝运行、模型 / provider 报错，或 `run_timeout` 到期被 sidecar 看门狗中止，抛 `AgentError`（`status_code` 带上 provider 的 HTTP 状态码，若有）。

## 对话状态

对话归 Python 侧的 agent 所有：`agent.messages` 是完整对话，每次请求原样发给 sidecar，回复再原样带回来。想开新话题就 `agent.reset()`（清空本地对话，也丢掉 sidecar 里对应的 agent），或者直接新建一个 `Agent`。

对话进行中可以插话：

```python
async def main() -> None:
    task = asyncio.create_task(agent.prompt("写一篇长文"))
    await agent.steer("顺便注意性能")  # 不打断当前这一轮，下一次模型请求时生效
    await agent.steer("改完再解释一下", follow_up=True)  # 排队，等这一轮结束再投递
    await task

    await agent.continue_run()  # 不加新输入，让 agent 再跑一轮：
    # 投递排队的 follow-up，或从被打断的消息续生成
```

同一 agent 的请求在 sidecar 里串行执行；不同 agent 在同一个 sidecar 里并发。

## 结构化输出

```python
from pydantic import BaseModel


class Summary(BaseModel):
    title: str
    points: list[str]


reply = await agent.prompt("总结这段文字", output_schema=Summary)
reply.structured_output.title
```

pi 没有 schema 模式，pi2py 把 JSON Schema 写进 system prompt，回复在 Python 侧解析并校验；失败会把错误作为下一轮发回模型重试，最多 `structured_retries` 次（默认 2），仍失败抛 `StructuredOutputError`。这些重试轮都在对话里——之后的 `prompt()` 会看到它们。

## 构造参数一览

| 参数 | 作用 |
| --- | --- |
| `instructions` | system prompt，字符串或字符串列表 |
| `thinking_level` | `off` / `minimal` / `low` / `medium` / `high` / `xhigh` / `max` |
| `run_timeout` | 单轮的秒数上限：超时后 sidecar 先中止这一轮再以 `AgentError` 结束，卡死的流不会永远阻塞调用方 |
| `structured_retries` | 结构化输出解析失败后的重试次数 |
| `skills` / `include_default_skills` | [Skills](skills.md) |
| `tools` | Python 函数直接作为工具：名字、描述、参数 schema 由函数名、docstring、类型注解推导，见 [工具：内联](tools.md) |
| `max_tokens` | 单轮回复的 token 上限，覆盖模型的默认值 |
| `mcp_servers` | [工具：MCP](tools-mcp.md) |
| `extensions` / `include_default_extensions` / `cwd` | [扩展：pi 插件](extensions.md)（默认加载已安装的 `billion-context`、`pi-hashline-edit-pro`） |
| `name` + `audit_dir` | 每轮写一条审计记录到 `<audit_dir>/<name>-<时间戳>-<id>.jsonl`（输入、输出、用量或错误） |
| `process` | 指定一个已启动的 `PiProcess`（同样绑定当前事件循环）；不传则用共享的那个（每个事件循环、每组 `node_path`/`sidecar_dir` 一个） |

`prompt(input, skill=...)` 把某个 SKILL.md 的正文强制注入这一轮，之后的对话不受影响（见 [Skills](skills.md)）。

## 运行环境

| 参数 | 作用 |
| --- | --- |
| `node_path` | 钉死 Node.js 可执行文件路径；传了就不再搜索 |
| `sidecar_dir` | 指定 sidecar 安装目录（默认在平台用户缓存目录下，Linux 通常为 `~/.cache/pi2py/sidecar-<hash>/`） |

pi2py 不读环境变量、`.env` 或配置文件；这些值由调用方从自己的配置系统取出来传进来。

## 异常

| 异常 | 场景 |
| --- | --- |
| `ModelResolutionError` | 找不到提供该模型的 provider，或裸模型名有歧义 |
| `StructuredOutputError` | 结构化输出重试后仍不符合 schema |
| `AgentError` | sidecar 拒绝了运行，模型 / provider 报错，或 `run_timeout` 到期被 sidecar 看门狗中止 |
| `NodeNotFoundError` | 找不到 Node.js ≥ 22.19.0 |
| `SidecarInstallError` | sidecar 依赖安装失败或超时 |
| `SidecarTimeout` | 传输层在等待预算内未收到响应 |
| `PiProcessError` | sidecar 未启动、崩溃、启动超时或协议不匹配 |
