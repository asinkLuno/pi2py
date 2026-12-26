# Sidecar 机制

pi 的 agent 核心是一个 Node 包（`@earendil-works/pi-agent-core`）。pi2py 不做移植，而是随 wheel 自带一个 **Node sidecar** 脚本，Python 侧通过 stdio 上的 JSONL 协议驱动它。这样：

- pi 的能力（agent 循环、模型接入、未来的工具/steer）始终跟随上游，零转译成本；
- Python 侧是一个 asyncio 门面 `Agent`；真正的 agent 循环与工具执行隔离在 Node sidecar 子进程里；
- 一个 sidecar 进程可承载多个 agent / 会话，按 session 链调度并发；崩溃被限制在进程边界内。

## 组件总览

| 组件 | 位置 | 职责 |
| ----------------- | --------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| sidecar 脚本 | `src/pi2py/node/sidecar.mjs`（随 wheel 分发） | Node 侧宿主：JSONL 帧解析、命令分发（按并发链）、装配 pi 的 `Agent`、转发流式 AgentEvent |
| 依赖清单 | `src/pi2py/node/package.json` + `package-lock.json` | 锁死 `pi-agent-core@1.10.0` / `pi-ai@1.10.0` / `pi-coding-agent@1.10.0` 的依赖树 |
| Node 发现 | `pi2py/_node.py` | 找到 ≥ 22.19.0 的 Node 运行时 |
| 首次安装 | `pi2py/_install.py` | 拷贝 sidecar 到用户缓存并 `npm ci` |
| 传输层（asyncio） | `pi2py/transport.py` (`PiProcess`) | 子进程生命周期 + JSONL 协议客户端：事件循环驱动 reader/stderr 任务，事件按请求 id 路由到 Future，`await request(...)` |
| 门面（asyncio） | `pi2py/agent.py` (`Agent`) | 一段对话的门面：`prompt()` / `stream()` / `steer()` 是协程 / 异步迭代器，翻译成 `agent.run` 等命令 |
| 渲染 | `pi2py/render.py` (`RunPrinter`) | rich 渲染流式 AgentEvent（`EventStream.print()` 的引擎） |

## 启动：找 Node → 装依赖 → 握手

`PiProcess.start()` 做三件事：

1. **`find_node()`**：定位一个 Node ≥ 22.19.0（pi 的要求）。搜索顺序：
   `PiProcess(node_path=...)`（传了就只认它）→ `PATH` → nvm（取最新）→ volta → asdf shim → `/usr/local/bin`、`/usr/bin`、`/opt/homebrew/bin` → fnm（取最新）。每个候选跑 `node --version` 验证，结果按路径缓存；全部失败时抛 `NodeNotFoundError`，错误信息列出每个候选被拒绝的原因。
1. **`ensure_sidecar(directory)`**：`directory` 未指定时缓存目录 `platformdirs` 用户缓存目录（Linux 通常为 `~/.cache/pi2py/`）下的 `sidecar-<hash>/`（`hash` 是随 wheel 分发的三个文件 sidecar.mjs + package.json + package-lock.json 的内容哈希前 12 位，任一变化就自动换目录重装——只看锁文件的话，升级后缓存里会跑旧 sidecar 脚本）。命中 `.complete` 标记直接返回；否则把 wheel 内的三个文件拷进暂存目录，`npm ci --ignore-scripts --no-audit --no-fund`（600s 超时），写 `.complete` 后原子 rename 成正式目录。并发安装靠 rename 竞态裁决：输了的一方发现目标已完整就直接复用。
1. **握手**：spawn `node sidecar.mjs`（cwd 为缓存目录），sidecar 自检 Node 版本后回发 `ready` 记录（协议版本 + Node 版本）。Python 校验协议号必须等于 2，15 秒超时或版本不符则 kill 进程并报错。

```mermaid
sequenceDiagram
    autonumber
    participant App as Python 调用方
    participant PP as PiProcess
    participant NS as find_node()
    participant IS as ensure_sidecar()
    participant NPM as npm ci
    participant SC as sidecar.mjs

    App->>PP: start()
    PP->>NS: find_node()
    Note over NS: node_path → PATH → nvm/volta/<br>asdf/fnm → 常见安装路径<br>逐个跑 node --version，要求 ≥ 22.19.0
    NS-->>PP: /path/to/node
    PP->>IS: ensure_sidecar()
    alt 缓存命中（.complete 存在）
        IS-->>PP: 用户缓存/sidecar-{hash}/
    else 首次使用
        IS->>IS: 拷贝 sidecar.mjs + package.json<br>+ package-lock.json 到暂存目录
        IS->>NPM: npm ci --ignore-scripts<br>--no-audit --no-fund（≤600s）
        NPM-->>IS: node_modules
        IS->>IS: 写 .complete，原子 rename 成正式目录
        IS-->>PP: 缓存目录
    end
    PP->>SC: spawn node sidecar.mjs（cwd=缓存目录）
    SC-->>PP: {"type":"ready","protocol":2,"node":"v22.x"}
    Note over PP: 校验 protocol == 2；<br>15s 未就绪则 kill 并抛错
    PP-->>App: 就绪
```

!!! note
`sidecar_dir` 可指定安装目录（测试与多项目共享一份安装）；`node_path` 可钉死 Node 路径。两者都是 `Agent` / `PiProcess` / `HarnessSettings` 的参数，pi2py 本身不读环境变量。

## 协议

协议仿 pi 自己的 RPC 模式（`packages/coding-agent/docs/rpc.md`），三条不变量：

- **stdout 只走协议**。一条 JSON 一个记录，严格 LF 分帧（CRLF 仅在收端容忍）。诊断一律走 stderr——两端的 JSON 解析器都**不许用 readline**，因为它还会按 U+2028/U+2029（JSON 字符串里合法）切行。
- **按 id 关联，不按顺序**。请求带字符串 `id`，响应回显它。sidecar 内部按“并发链”调度：`ping` / `echo` / `selfcheck` / `emit-test-event` / `agent.steer` / `die` 等共享一条 global 链顺序执行；无 `sessionId` 的 `agent.run` 与 `sleep` 走 detached 并发；带 `sessionId` 的 `agent.run` / `agent.continue` / `session.clear` 按 `session:<id>` 链串行，不同 session 的 run **并发执行**。Python 侧用 `id → pending` 表 + `threading.Event`（线程版）或 `asyncio.Future`（asyncio 版）做异步匹配。
- **关 stdin 即优雅退出**。sidecar 收到 stdin `end` 后先等待在途命令排空、关闭已连的 MCP client，再 `exit(0)`。
- **超时中断，双层看门狗**：Python 侧请求超时时发送带外控制帧 `{"type": "abort", "id": "..."}`（不进任何命令链），sidecar 按 id 找到对应 run 触发 `agent.abort()`（不带 id 则 abort 全部活跃 run）。另外 `agent.run` 的 payload 可带 `timeoutSeconds`：sidecar 自己起 setTimeout 看门狗，超时先 abort 再报错——Python 门面的 `run_timeout` 参数走的就是这一层（传输层等待预算 = `timeoutSeconds` + 10s 宽限），比杀进程温和且协议不乱。
- **中途转向不打断 run**。`agent.steer`（`sessionId` + `text`，`followUp: true` 则排队到本轮结束后）把文本作为 user 消息注入 sidecar 里该 agent 正在进行的 run，下一次模型请求即带上它——命令本身走 global 链，不等该 session 链上的 run 排空；`agent.continue` 则把该 agent 继续 run（转交排队中的 steer/followUp，或从被打断的 user/tool-result 消息续生成），结果包与 `agent.run` 同构（`runResult` 共享）。

### 记录类型（sidecar → Python）

| `type` | 含义 | Python 侧处理 |
| ---------- | --------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| `ready` | 握手：协议版本 + Node 版本 | 校验 protocol == 2，放行 `start()` |
| `response` | 某 id 请求的应答（`success` + `data`/`error`） | 按 id 弹出 pending，唤醒等待线程 |
| `event` | 异步事件流：测试事件，或 `agent.run` 流式转发的 AgentEvent（回显请求 `id`） | 回显在途请求 id 的交给该请求的 `on_event`，其余走构造时的全局 `on_event`，都在 reader 线程内回调 |
| `fatal` | 进程级致命错误（uncaughtException 等） | 记录并使 `start()` 抛错；存活中的请求收到 `PiProcessError` |
| `tool_call` | 模型调用了内联工具：`id`（`py_` 前缀的调用 id）+ `scope`（该 agent 的 `sessionId`）+ `name` + `args` | 在 reader 任务里执行 `bind_tools(scope, ...)` 绑定的函数，以同 id 的 `response` 回答（见 [工具：内联](tools.md)） |

请求方向的主体是命令 `{"id": "...", "type": "<命令>", ...payload}`；此外 Python 还会发两种非命令记录：带外的 `abort`，以及回答 `tool_call` 的 `response`（与命令应答同构，id 为 `py_` 前缀的调用 id）。

### 一次请求：`Agent.prompt()` 的完整回路

```mermaid
sequenceDiagram
    autonumber
    participant T as 调用方协程
    participant P as PiProcess
    participant R as reader 任务
    participant S as sidecar.mjs
    participant A as pi Agent (Node)

    T->>P: Agent.prompt("hi") → request("agent.run", payload)
    P->>P: 分配 id="7"，登记 pending
    P->>S: {"id":"7","type":"agent.run",...} + LF
    S->>S: JSONL 分帧（只按 \n 切）；有 sessionId 的 run 在各自的链上并发执行
    S->>A: 懒加载 pi → 按 api 选 factory（openai-completions / anthropic-messages / openai-responses）<br>createProvider + createModels → new Agent(重放 payload.messages) → prompt(input) → waitForIdle()
    A-->>S: runResult：content + messages（不含 system）+ newMessages（本轮新增）
    S-->>R: {"type":"response","id":"7","success":true,"data":{...}}
    R->>R: 按 id 取出 pending，set_result
    R-->>T: 唤醒 await 中的 request()
    T->>T: 组装 Reply(content, usage, messages)，并存为 agent.messages
```

要点：

- pi 包在 sidecar 里**懒加载**——`ping` 启动时很轻，首次 `agent.run` 才 import；扩展宿主也只在首次需要时加载。
- provider 装配照搬 models.json 自定义条目：按 `api` 选择 `openai-completions` / `anthropic-messages` / `openai-responses` 的 API factory，`compat` 原样透传给每个模型；`sessionHeader` 指定的 header 会带上本次会话 id。
- 命令内的异常（provider 配置错误、网络、模型报错）被 sidecar 捕获，变成 `success:false` 的响应——命令失败不会杀进程；只有 uncaughtException / unhandledRejection 才发 `fatal` 并退出。
- **不同 session 并发，同一 session 串行**。不传 `process` 的 `Agent` 每个事件循环、每组相同的 `node_path`/`sidecar_dir` 共用一个 `PiProcess`（`pi2py.transport.shared_process()`，首次使用时启动，随事件循环关闭而关闭）。

### 流式运行：`agent.run` + `stream: true`

请求带 `stream: true` 时，sidecar 给 pi 的 `Agent` 挂一个 `subscribe` 监听器，把每个 AgentEvent 转成 `event` 记录（带 `kind:"agent"`、回显请求 id）发给 Python，**最后才发 response**。`message_update` 事件只转发 delta（事件自带的 partial 是「到目前为止的完整消息」，整条转发是 O(n²) 字节）；`message_end` 会带回完整消息，状态在消息边界自然对齐。

Python 侧 `agent.stream(input)` 返回 `EventStream`（异步迭代器）：内部先 `await request(..., on_event=...)` 拿到流对象，再逐个取出按请求 id 路由过来的 `AgentEvent`；response 到达后流结束（命令失败则在 drain 完事件后抛出）。`await stream.print()` 就是消费同一个流，用 `render.py` 的 `RunPrinter`（rich）渲染：dim 思考流 + Live markdown，思考不落最终输出。

```mermaid
sequenceDiagram
    autonumber
    participant T as 调用线程（生成器）
    participant W as pi2py-agent-run 线程
    participant R as reader 线程
    participant S as sidecar.mjs

    T->>W: stream(input) 启动 worker
    W->>S: {"id":"7","type":"agent.run","stream":true,...}
    S->>S: agent.subscribe(listener)
    S-->>R: {"type":"event","kind":"agent","id":"7","event":{...delta...}}
    R-->>T: 按 id 路由到 on_event → 队列 → yield AgentEvent
    S-->>R: {"type":"response","id":"7","success":true,"data":{...}}
    R-->>W: 唤醒阻塞中的 request()
    W-->>T: 队列放入哨兵，生成器结束
```

## 退出与故障

```mermaid
sequenceDiagram
    autonumber
    participant App as Python 调用方 / atexit
    participant P as PiProcess
    participant S as sidecar.mjs

    App->>P: close()
    P->>S: 关闭 stdin
    S-->>S: stdin 'end' → process.exit(0)
    P->>P: wait(5s)，join reader/stderr 线程
    opt 5s 内未退出
        P->>S: terminate() → 2s → kill()
    end

    alt 命令级失败
        S-->>P: {"type":"response","id":..,"success":false,"error":"..."}
        Note over P: 抛 SidecarCommandError
    else 进程崩溃 / fatal
        S-->>P: {"type":"fatal","message":"..."}，随后 exit(1)
        Note over P: 未完成的请求全部收到 PiProcessError<br>（exit code + stderr 末尾 200 行）
    else 响应超时
        Note over P: 抛 SidecarTimeout
    end
```

工程细节：

- **优雅退出**：`await close()` 关 stdin（sidecar 自行退出），等 5s，不行就 `terminate()`，再 2s 后 `kill()`。幂等，可重复调用。
- **退出兜底**：所有活着的 `PiProcess` 注册在一个 `weakref.WeakSet` 里，`atexit` 钩子在解释器退出时直接 `kill()` 掉仍存活的进程，避免留下孤儿 Node 进程。
- **崩溃检测**：stdout 流 EOF（reader 任务结束）即判定死亡，所有在途请求立刻收到 `PiProcessError`，错误信息带上退出码和 stderr 末尾若干行——通常是定位问题的关键。
- **stderr 环形缓冲**：sidecar 的诊断输出保存在最近 200 行的环形缓冲里，不刷屏但出错时拿得到。
- `PiProcess` 绑定创建它的那个事件循环，可用 `async with` 自动 `await close()`；共享进程由 `shared_process()` 管理，随事件循环结束而关闭。

## 错误类型速查

| 异常 | 场景 |
| --------------------- | ------------------------------------------------ |
| `NodeNotFoundError` | 找不到 ≥ 22.19.0 的 Node |
| `SidecarInstallError` | `npm ci` 失败/超时，或 npm 找不到 |
| `PiProcessError` | 未启动、已死亡、启动超时、协议不匹配、进程消失 |
| `SidecarCommandError` | 命令被 sidecar 拒绝或执行报错（`success:false`） |
| `AgentError` | 门面层：sidecar 拒绝运行、模型 / provider 报错，或 `run_timeout` 看门狗中止 |
| `SidecarTimeout` | 超时未收到响应 |

## 命令一览

| 命令 | 用途 |
| ----------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ping` | 探活，返回 Node 版本 |
| `echo` | 回声，传输层测试 |
| `selfcheck` | 验证 npm 安装的 pi 包真的能加载 |
| `emit-test-event` | 发一条 `event` 记录（回显请求 `id`），测试事件分发与按 id 路由 |
| `agent.run` | 跑一次 prompt 到结束：sidecar 按 payload 新建 pi Agent 并重放 `messages[]`。必填 `model` / `provider` / `input`；可选 `instructions` / `messages` / `sessionId`（登记常驻条目供 steer/continue 使用）、`stream`（转发流式 AgentEvent）、`thinkingLevel`、`timeoutSeconds`（sidecar 看门狗）、`mcpServers[]`（含 `toolPrefix` / `toolTimeoutSeconds`）、`skills[]`（注册 `read_skill` 并拼 `<available_skills>` 提示块）、`extensions[]` + `cwd`（加载 pi 扩展插件并合并其激活的工具，见 [扩展](extensions.md)）、`tools[]`（内联工具定义 `{name, description, parameters}`，调用经 `tool_call` 记录回到 Python，见 [工具：内联](tools.md)）、`maxTokens`（本轮回复的 token 上限，覆盖模型默认值） |
| `session.clear` | 丢弃某个 `sessionId` 的常驻条目，返回 `{cleared, dropped}`；对应 `Agent.reset()` |
| `agent.steer` | 向某 agent 进行中的 run 注入文本（`sessionId` + `text`，`followUp` 排队到本轮结束后），不等该 run 排空 |
| `agent.continue` | 让某 agent 继续下一轮（投递排队的 steer / follow-up，或从被打断的消息续生成），结果包与 `agent.run` 同构 |
| `sleep` | 阻塞指定毫秒，超时路径测试钩子（并发执行，不占 global 链） |
| `die` | 模拟崩溃（延迟按指定退出码退出） |

## 常驻 agent（resident agent）

每个 `Agent` 有一个固定的 `sessionId`。sidecar 用 `Map` 保存
`sessionId → {agent, model}`（LRU，上限 64），但 `agent.run` **每次都会新建一个 pi Agent**：
按 payload 里的 `messages[]`、`instructions`、模型、工具和 skills 重建，然后 `prompt(input)`。
新建的 agent 会替换同 `sessionId` 的常驻条目，供运行中的 `agent.steer` 和之后的
`agent.continue` 使用；上一次 run 的内存状态不会跨 run 复用。

- 对话归 Python 侧所有：每次回复都带回完整 `messages`，`Agent.messages` 保存它并在下次
  请求时原样发回。常驻条目只服务于 `steer` / `continue`，被淘汰不影响对话本身。
- 同一 session 的 `agent.run` / `agent.continue` / `session.clear` 在专属链上**串行**，不同 session **并发**。
- `agent.steer` / `agent.continue` 在该 `sessionId` 还没有常驻条目（未跑过任何一轮，或已被 LRU 淘汰 / `session.clear`）时返回错误。
- 门面层的 `Agent.steer()` / `Agent.continue_run()` / `Agent.reset()` 对应这三个命令，用法见
  [Agent 用法](agent.md)；`Reply.new_messages` 只含本轮新增的 messages。

## 相关文档

用户侧 API 见 [Agent 用法](agent.md)；MCP 的连接与工具映射、skills 的 `<available_skills>` 提示块与 `read_skill` 工具都在 sidecar 里实现，分别见 [工具：MCP](tools-mcp.md) 和 [Skills](skills.md)。
