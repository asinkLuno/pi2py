# 最佳实践

这页不讲 API 细节（见 [Agent 用法](agent.md)、[模型配置](models.md)、[工具：内联](tools.md)、[工具：MCP](tools-mcp.md)、[Harness](harness.md)），只讲怎么把它们用对：先建立几条心智模型，再按场景给出做法与原因。

## 先建立心智模型

三件事决定了几乎所有"该怎么写"：

1. **`Agent` 就是一段对话，对话归 Python 所有。** 每一轮都把 `agent.messages` 整份发给 sidecar，sidecar 新建一个 pi Agent 重放后再接新输入，回复带回完整 `messages` 再存回 `agent.messages`。所以对话状态只存在一个地方（你的进程里），sidecar 崩溃不会丢对话；代价是每轮请求体随对话线性增长。
1. **sidecar 是进程，不是库。** 它随 wheel 分发、首次使用时 `npm ci` 到用户缓存目录、按事件循环共享。启动要等握手，崩溃以 `PiProcessError` 冒出来，在途请求全部失败，下一次调用自动重建。
1. **同一 `Agent` 一次只跑一轮。** `prompt` / `stream` / `continue_run` 共用一把轮锁，并发调用会排队；想并行就用多个 `Agent`，它们共享同一个 sidecar。

## 生命周期：一切发生在一个事件循环里

`PiProcess` 绑定启动它的事件循环，共享 sidecar 随事件循环结束而退出。因此：

```python
async def main() -> None:
    agent = Agent(model="provider/model")
    print(await agent.prompt("你好"))


asyncio.run(main())
```

- 不要把 `Agent` 或 `PiProcess` 存到模块全局，再到另一个 `asyncio.run()` 或另一个线程里使用：它们持有的锁、Future 和子进程都属于旧循环。

- 需要改 Node 路径、sidecar 目录或子进程环境时自己起进程，显式关闭，再注入：

  ```python
  async with PiProcess(env={"MY_TOKEN": token}) as process:
      agent = Agent(model="provider/model", process=process)
  ```

- `Harness` 不传 `process` 时会起一个**自己专属**的 sidecar，`async with Harness(...) as h:` 退出时才关闭；不这样写，进程会留到解释器退出时被兜底 kill。

## 配置：错误在构造时暴露

`Agent(...)` 在构造阶段就解析模型、加载 skills、校验工具签名与 MCP 配置；`ModelResolutionError` / `ValueError` / `TypeError` 都在第一次 `await` 之前抛出，不消耗模型调用。扩展路径不存在、MCP server 起不来则在首轮 `agent.prompt` 里、调用模型之前失败。因此：

- 在程序入口处构造 `Agent`，不要藏在会被反复调用的函数里：配置问题在启动时暴露，而不是在第一次真实请求时。
- 密钥不要写死。provider 字典里写 `"apiKey": "${DIANXIAN_API_KEY}"`，由 `Provider` 从环境变量展开，变量缺失时报错。

## 对话：何时 reset，何时新建

- `agent.messages` 每轮整份重放，token 随轮数累积。长任务要盯 `reply.usage.input_tokens`，接近模型的 `contextWindow` 时开新对话：换话题用 `reset()`；换指令、换工具集、换模型则新建 `Agent`——这些在构造时固定，之后改不了。
- `thinking_level` 只对 `reasoning=True` 的模型生效，其他模型会被静默忽略。
- `steer()` / `continue_run()` 依赖 sidecar 里的常驻会话：至少跑过一轮才能用；会话被 LRU 淘汰或 `reset()` 之后再调用会报错。

## 调用方式：按需要选

| 需要 | 用 |
| --- | --- |
| 只要结果 | `await agent.prompt(input)` |
| 自己消费增量（推 WebSocket、写文件、自定义 UI） | `async for event in agent.stream(input)` |
| 终端里看过程 | `await agent.stream(input).print()` |
| 结构化输出 | `await agent.prompt(input, output_schema=Model)` |
| 可能中途不要了 | `async with agent.stream(input) as stream:` |

- **提前退出流要负责收尾。** `async with` 退出时会取消在途的那一轮并立刻释放轮锁，这一轮不会进入 `agent.messages`。想"不看了但让它跑完"，用 `await stream.drain()`，或者 `asyncio.create_task(agent.prompt(...))` 放到后台。
- `stream()` 不接受 `output_schema`；需要结构化输出就用 `prompt()`。
- `reply.content` 是本轮最后一条 assistant 文本；模型以工具调用收尾时它可能是空字符串，过程看 `reply.tool_calls` 和 `reply.new_messages`。

## 结构化输出：当作"带校验的普通一轮"

- `output_schema=` 不是 provider 的原生 JSON 模式：schema 写进 system prompt，回复在 Python 侧解析。输出不合规时错误会作为下一轮发回去重试，**重试轮留在对话里**，token 累加在 `reply.usage`。
- 要确定性失败或省钱：`structured_retries=0`。要提高一次通过率：在 `instructions` 里说明输出要求，schema 字段写 `Field(description=...)`。
- 重试耗尽抛 `StructuredOutputError`；它不是 `AgentError`，不会被模型的瞬时故障重试逻辑接住。

## 工具：先选对承载方式

| 情况 | 用 |
| --- | --- |
| 几个本进程内的 Python 函数 | `Agent(tools=[fn, ...])` |
| 已有的、跨进程 / 跨语言 / 需要隔离的服务 | `Agent(mcp_servers=[McpServer(...)])` |
| pi 生态的搜索、编辑类能力 | `extensions=[...]` |

内联工具的硬规则：

- **阻塞函数写成 `async def` 并 `await asyncio.to_thread(...)`。** 工具在 sidecar 的读任务里被调用，同步函数会直接阻塞事件循环：所有 agent、所有请求一起停。
- 不要捕获工具里的异常再返回字符串，直接抛：pi2py 会把 `异常类型: 消息` 作为 `isError` 结果交还给模型，模型能据此修正。
- docstring 就是给模型看的描述，写清"什么时候用、每个参数是什么"。不要用 `*args` / `**kwargs`（构造时 `TypeError`），`functools.partial` 也不能当工具。

MCP 工具：`env` 会整体替换继承的环境变量而不是合并，需要 `PATH` 等就自己写进去；多个 server 用 `tool_prefix` 防重名；慢工具设 `tool_timeout`。

## 超时与重试

- 无人值守的调用一律设 `run_timeout`：sidecar 侧看门狗到点先 abort 再报错，卡死的流不会永远占着轮锁。

- 重试判断用异常属性，不要匹配错误文本：

  ```python
  try:
      reply = await agent.prompt(input)
  except AgentError as exc:
      if not exc.retryable:
          raise
  ```

- `AgentError` 是 `SidecarCommandError` 的子类，后者又是 `PiProcessError` 的子类。`except` 从具体到宽泛写；只捕获到 `PiProcessError` 说明是进程级故障：所有在途请求都失败，共享进程会在下次调用时自动重建，通常直接重试整个调用即可。

## 可观测：审计与用量

- `Agent(name="summary", audit_dir=...)` 每轮写一条 JSONL（输入、输出、用量或错误），成功失败都写；目录不可写只告警不抛错。给每个 agent 起有意义的 `name`，审计文件名就是它开头的。
- `reply.usage.cost` 由模型配置里的 `cost` 乘以 token 数得出；models.json 里 `cost` 填 0 则恒为 0。要算钱就把真实价格写进配置。
- 需要看协议级流量时 `PiProcess(on_record=lambda direction, record: ...)` 能看到每条收发的记录；`process.stderr_tail` 保存 sidecar 最近的 stderr，崩溃排错先看它。

## Harness：配置来源、会话与缓存

- `HarnessSettings()` 是纯 pydantic 模型，**不读**环境变量、`.env` 或 `pi2py.toml`；需要这些来源必须显式 `HarnessSettings.from_env()`。正因为它不读环境，才能原样嵌进你自己的 `BaseSettings`。
- `session=True`（节点级或 `ask(..., session=True)`）让同一 run 内同一节点复用一个 `Agent`，多次 `ask` 共享对话；但会话 agent 固定第一次的配置，之后同一节点改了 model / tools 会抛 `HarnessError`。只有真正需要上下文延续的节点才开。
- 节点缓存按**节点 id + 输入 + 状态 + 模型**命中，prompt 文本不在键里：改了 prompt 不会让旧缓存失效，调 prompt 时清缓存或换节点 id。缓存命中的节点不会重新执行，所以可缓存节点必须是纯函数。
- `verbose=True` 只作用于那一次 `run`；同一 harness 同一时刻只跑一个 run。

## 部署环境

- 需要 Python ≥ 3.15、Node ≥ 22.19.0，首次使用会 `npm ci`（最长 600 s）到用户缓存目录。容器或 CI 里先跑任意一次 `prompt` 预热，或把 `PI2PY_SIDECAR_DIR` 指向挂载的缓存卷，避免首个请求等安装。
- 用 `PI2PY_NODE` 钉死 Node 路径，不依赖 PATH 搜索。
- 默认扩展只加载 `~/.pi/agent/npm/node_modules` 里已安装的 `billion-context`、`pi-hashline-edit-pro`，没装就跳过。扩展是本地代码，只加载信任的包；不需要就 `include_default_extensions=False`。
