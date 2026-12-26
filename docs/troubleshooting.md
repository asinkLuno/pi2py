# 故障排查

按你看到的现象查。每条给出原因和处理办法；需要更多信息时看文末的「调试手段」。

## 首次调用卡住几分钟

**现象**：第一次 `await agent.prompt(...)` 长时间没有输出，之后正常。

**原因**：pi2py 在把 sidecar 依赖 `npm ci` 到缓存目录（上限 600 s），之后命中缓存就不再安装。

**处理**：

- 容器、CI 或批量部署里，在构建阶段预热一次：跑任意一个 `prompt`，或者直接调用 `ensure_sidecar()`。
- 把 `PI2PY_SIDECAR_DIR` 指向一个持久化的缓存卷，让安装只发生一次。
- 升级 pi2py 后会再装一次：缓存目录名带 wheel 内 sidecar 文件的内容哈希，文件变了就换目录重装。

## `NodeNotFoundError`

**现象**：`pi2py needs Node.js >= 22.19.0 ... Candidates considered: ...`

**原因**：找不到 Node，或找到的版本低于 22.19.0。搜索顺序是 `$PI2PY_NODE`、`PATH`、nvm、volta、asdf。

**处理**：报错里列出了检查过的路径。装一个 Node 22（如 `nvm install 22`），或者用 `PI2PY_NODE` 直接指向 node 可执行文件。用 nvm 装的 Node 如果没有 `nvm use` 过，可能不在 `PATH` 里——pi2py 会扫 nvm 目录，但显式设 `PI2PY_NODE` 最稳。

## `SidecarInstallError`

| 报错 | 原因 | 处理 |
| --- | --- | --- |
| `npm not found next to <node> or on PATH` | 找到了 node 但旁边没有 npm | 把 npm 所在目录加进 `PATH`，或换一个完整的 Node 发行版 |
| `npm ci` 执行失败（`failed to run in <dir>`） | npm 进程启动失败或网络不通 | 检查网络与 npm 源（`npm config get registry`），修好后删掉该目录重试 |
| `refusing to replace <dir>: it exists but is not a pi2py sidecar directory` | `PI2PY_SIDECAR_DIR` 指向了一个不是 pi2py 创建的目录 | 把它指向空目录，或指向以前由 pi2py 安装的目录 |

## `sidecar did not report ready within 15s`

**现象**：`PiProcessError`，报错后半段是 sidecar 的 stderr。

**原因**：进程起来了但握手没完成——通常是 sidecar 启动时抛了异常。

**处理**：看报错里附带的 stderr。常见来源：

- Node 版本不满足 sidecar 内某个依赖的要求：换 Node 22 LTS。
- 缓存目录损坏（`node_modules` 不完整）：删掉 `PI2PY_SIDECAR_DIR` 指向的目录，让它重装。
- 需要更长启动时间（慢盘、首次加载）：`PiProcess(startup_timeout=60)`，再把该进程传给 `Agent(process=...)`。

## `PiProcessError: sidecar exited (code ...)`（运行中崩溃）

**现象**：所有在途请求同时失败；共享 sidecar 的下一次调用会自动重建。

**原因**：sidecar 进程退出。扩展加载失败、内存不足、被容器 OOM kill 都会这样。

**处理**：

- `process.stderr_tail` 保存最近 200 行 stderr，先看它。
- 如果是刚加的扩展导致的：`Agent(extensions=[...])` 里的包必须是能在 sidecar 里 `import` 的 ESM 包；先用 `include_default_extensions=False` 排除默认扩展的影响。
- 用 `async with PiProcess(...) as p:` 持有进程，崩溃后 `p.alive` 为 `False`，可以据此决定重建还是退出。

## `ModelResolutionError`（构造 `Agent` 时）

| 报错片段 | 原因 | 处理 |
| --- | --- | --- |
| `unknown provider '<id>'; known: [...]` | `provider/model` 里的 provider 没注册 | 对照 `known:` 列表改 id，或用 `provider=` / `registry=` 注册它 |
| `no provider offers model '<id>'` | 不带 provider 的模型 id 在任何 provider 里都没声明 | 写成 `provider/model`，或在 provider 的 `models` 里加上它 |
| `model '<id>' is ambiguous; qualify it as provider/model` | 多个 provider 都声明了同名模型 | 写全 `provider/model` |
| `model '<id>' not in provider '<p>'; available: [...]` | provider 声明了 `models`，但没有这个 id | 对照 `available:` 改 id；或从 provider 里去掉 `models` 让服务端判断 |
| 信息里带 `${...}` | `${VAR}` 对应的环境变量未设置 | `export` 该变量后再启动；不要把密钥写死在文件里 |
| `provider keyed 'a' has id 'b'` | `ModelRegistry({"a": {"id": "b", ...}})` 键与 `id` 不一致 | 让二者相同 |

模型配置的字段含义见[模型配置](models.md)。

## `AgentError`（运行中，模型 / provider 报错）

`AgentError.status_code` 是从错误文本里解析出的 HTTP 状态码（没有则为 `None`），`retryable` 对 408、429、500、502、503、504 为 `True`，其他情况看错误文本是否匹配瞬时故障模式。

| `status_code` | 常见原因 | 处理 |
| --- | --- | --- |
| 401 / 403 | 密钥缺失、过期或无权访问该模型 | 检查 `apiKey` 与它引用的环境变量 |
| 404 | `baseUrl` 拼错（少了或多了 `/v1`），或模型 id 不存在 | 用 `curl` 直接请求 `<baseUrl>/models` 确认 |
| 400 | 请求格式与服务端不兼容 | 调整 provider 的 `compat` 开关，见[模型配置](models.md) |
| 429 | 限流 | 等 `Retry-After` 后重试；`exc.retryable` 为 `True` |
| 500 / 502 / 503 / 504 | 服务端故障 | 直接重试 |

不要靠匹配错误文本做分支，用 `status_code` 和 `retryable`。

## `SidecarTimeout` / 超时

**现象**：`SidecarTimeout`（命令在超时内没有应答）或 `AgentError` 且信息提到被看门狗中止。

**原因**：`run_timeout` 到期，sidecar 先 abort 这一轮再报错；传输层的等待预算是 `run_timeout + 10 s`，超出则是 `SidecarTimeout`。

**处理**：合理设置 `run_timeout`——它应该大于模型最慢一次回复的时间。被中止的那一轮不会写入 `agent.messages`，可以直接重试。

## `steer()` / `continue_run()` 报错

**现象**：`SidecarCommandError`，信息为 `no resident session ... (no turn has run on this agent yet)`。

**原因**：这两个命令依赖 sidecar 里保留的上一轮会话。至少成功跑过一轮才能用；`reset()` 会清掉它；sidecar 保留的会话数有上限，长时间不用会被淘汰。

**处理**：需要延续对话就直接 `prompt()`——`agent.messages` 在 Python 侧，不受影响。

## 工具调用之后整个程序停住

**现象**：模型发起了工具调用，之后没有任何事件，其他 `Agent` 也不响应，CPU 空闲。

**原因**：内联工具是同步函数且耗时长（网络、磁盘、`time.sleep`）。它在事件循环上直接执行，阻塞了整个进程。

**处理**：把工具写成 `async def`，阻塞部分放进 `await asyncio.to_thread(...)`。细节见[工具：内联](tools.md)。

## 扩展或 MCP server 相关

- 指定 `extensions=[...]` 的包加载失败：首轮 `prompt` 在调用模型之前抛错，错误里有包名。只加载信任的、已安装在 `~/.pi/agent/npm/node_modules` 的包。
- 默认扩展（`billion-context`、`pi-hashline-edit-pro`）没装会静默跳过，不会报错。
- MCP server 起不来：首轮 `prompt` 在调用模型之前失败。`McpServer.env` 会**整体替换**子进程环境，`npx` 之类的命令需要 `PATH` 时要自己写进去。

## 调试手段

- **日志**：`logging.getLogger("pi2py").setLevel(logging.DEBUG)`。`thinking_level` 被忽略、审计目录不可写这类不打断程序的问题只在日志里出现。
- **协议记录**：`PiProcess(on_record=lambda direction, record: ...)` 收到每一条收发的 JSONL 记录，`direction` 是 `"tx"` 或 `"rx"`。
- **stderr**：`process.stderr_tail` 是 sidecar 最近 200 行 stderr；`PiProcessError` 的信息里也会附带。
- **审计文件**：`Agent(audit_dir=...)` 把每轮的输入、输出、用量或错误写成 JSONL，适合事后比对模型到底收到了什么。
- **只测到 sidecar 为止**：用 [测试](testing.md) 里的假 provider 替换真实模型，可以分清问题出在你的代码、pi2py，还是模型服务端。
