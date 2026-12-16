# pi2py 架构：从 sidecar 到 harness

本文记录当前实现的模块分层与关键取舍，对应仓库最新代码。面向使用者的细节见 [Agent 用法](agent.md)、[Harness](harness.md)、[Sidecar 机制](sidecar.md)。

## 0. 分层

```mermaid
flowchart TB
    L4["L4 harness：图编排 · 记录 · 重跑 · 血缘 · UI<br/>pi2py.harness"]
    L3["L3 agent：Agent / AsyncAgent / Reply / 结构化输出<br/>pi2py.agent, pi2py.async_agent"]
    L2["L2 model：Provider / ModelRef / ModelRegistry<br/>pi2py.model"]
    L1["L1 transport：PiProcess / AsyncPiProcess / 进程复用<br/>pi2py.transport, pi2py.async_transport"]
    L0["L0 sidecar：Node 子进程，JSONL 协议<br/>src/pi2py/node/sidecar.mjs"]
    L4 --> L3 --> L2 --> L1 --> L0
```

依赖只允许向下：`harness → agent → model → transport`。harness 不自己拼 provider 字典，也不直接处理 sidecar 协议。

## 1. 模型层（`pi2py.model`）

```python
class Provider(BaseModel):
    id: str
    name: str | None = None
    base_url: str | None = None       # camelCase baseUrl 也接受
    api: str = "openai-completions"   # sidecar 支持 openai-completions / anthropic-messages / openai-responses
    api_key: str | None = None        # 支持 ${VAR}，构造时展开；变量缺失即报错
    headers: dict[str, str] = {}
    session_header: str | None = None
    compat: dict[str, Any] = {}
    models: list[ModelInfo] = []

class ModelRegistry:
    @classmethod
    def from_pi_config(cls, path=None) -> ModelRegistry   # 默认 ~/.pi/agent/models.json
    @classmethod
    def default(cls) -> ModelRegistry
    def register(self, provider) -> None
    def resolve(self, spec: str | ModelRef) -> ResolvedModel
```

- `Provider` 与 `models.json` 的自定义 provider 条目同构，构造时校验并展开 `${VAR}`。
- `ModelRegistry` 按 `provider/model` 或裸 `model` 解析模型；裸名匹配多个 provider 时抛 `ModelResolutionError`。
- `Agent` 的 provider 来源：内联 `provider=...` 优先；否则用传入的 `registry`，再否则用 `settings.providers`（若有），最后回退到 pi 的 `models.json`。

## 2. Agent 门面（`pi2py.agent` / `pi2py.async_agent`）

```python
agent = Agent(model="provider/model", instructions="...", skills=[...], mcp_servers=[...])

reply = agent.prompt("…")                       # Reply
events = agent.stream("…")                      # EventStream，迭代 AgentEvent
agent.steer("换个角度")
agent.continue_run()
agent.reset()
```

- `Agent` 对象就是一段对话：`agent.messages` 保存完整对话，每次 `agent.run` 都把完整 `messages` 发给 sidecar，回复再带回并更新本地对话。没有 `Session` / `persist_session`。
- 结构化输出（`prompt(..., output_schema=Model)`）：把 JSON Schema 写进 system prompt，Python 侧解析并做 pydantic 校验；失败则把校验错误作为下一轮发回模型重试，最多 `structured_retries` 次（默认 2），仍失败抛 `StructuredOutputError`。
- `skill=...` 只把指定 SKILL.md 的正文追加到这一轮 instructions；`skills=` 在构造时解析并随每次 `agent.run` 发送。
- 同步与异步共用 `_AgentCore`（构造校验、payload、对话、结构化重试）；`AsyncAgent` 的 `prompt()` / `steer()` / `continue_run()` / `reset()` 是协程，`stream()` 返回 `AsyncEventStream`。
- 不传 `process` 时：同步 `Agent` 共用进程级 `shared_process()`；`AsyncAgent` 每个运行中的事件循环共用一个 `shared_async_process()`。`Agent` 本身不是上下文管理器；`PiProcess` / `AsyncPiProcess` 才是。

## 3. Sidecar 与传输

- Python 与 sidecar 通过 stdio 上的 JSONL 协议通信，按请求 `id` 关联响应，事件也在同一通道按 id 路由。协议细节见 [Sidecar 机制](sidecar.md)。
- 每个 `agent.run` 都会在 sidecar 里**新建** pi Agent，按本次 payload 重放 `messages[]`、`instructions`、模型、工具和 skills；`sessionId` 用来把最新 agent 存入 `residentAgents`（LRU 上限 64），仅服务于 `agent.steer` / `agent.continue`，不负责跨 run 复用内存对话。
- 并发按链调度：同一 `sessionId` 的 `agent.run` / `agent.continue` / `session.clear` 串行；不同 session 并发；`ping` / `echo` / `selfcheck` / `agent.steer` 等走全局链；无 `sessionId` 的 run 与 `sleep` 走 detached 并发。
- 取消：带外控制帧 `{type:"abort", id?}` 不进命令链；`run_timeout` 由 payload 的 `timeoutSeconds` 在 sidecar 内启动看门狗，超时先 `agent.abort()` 再报错。
- MCP 连接与 `read_skill` 工具都在 sidecar 内装配；MCP 连接按 server 定义进程内缓存，断开/失败时驱逐以便下次重连。

## 4. 存储（`pi2py.harness.db`）

SQLite 表：`runs`、`attempts`、`blobs`、`artifacts`。

- `runs`：`id, graph, status, inputs, output, error, parent_run_id, from_node, created_at, finished_at`。
- `attempts`：每次节点尝试一行，含 `run_id, seq, node_id, status, inputs, state_before, output, error, usage, model, started_at, finished_at, parent_attempt_id`，`UNIQUE(run_id, seq)`。
- `blobs` 内容寻址：`sha256, media_type, size, content, path`；大产物（默认超过 1 MiB）落盘到 `blob_dir`，`content` 为空、`path` 记文件路径。
- `artifacts`：`attempt_id, name, sha256`，主键 `(attempt_id, name)`。
- 重跑不覆盖历史：不带 `from_node` 的原地重试在同一 run 新建 attempt；带 `from_node` 的 rerun 创建子 run，并复制上游尝试为 `status="copied"` 的记录，保留血缘。

## 5. 图编排（`pi2py.harness.graph`）

```python
class State(BaseModel):
    topic: str = ""

h = Harness(state_type=State, output_type=Report, name="essay",
            settings=HarnessSettings(model="provider/model"))

@h.step
def collect(ctx: NodeContext[State]) -> str:
    ctx.artifact("notes.txt", f"notes on {ctx.state.topic}", media_type="text/plain")
    return "raw notes"

draft = h.ai("draft", "Write about {state.topic}, using: {inputs}")
score = h.ai("score", "Rate the draft", output=Score)

h.add(
    h.edge_from(h.start_node).to(collect),
    h.edge_from(collect).to(draft),
    h.edge_from(draft).to(score),
    h.edge_from(score).to(h.end_node),
)

result = h.run()
```

- 节点只支持函数形态：`@h.step` 装饰 `fn(ctx)`，或 `h.ai(node_id, prompt, ...)`；pydantic-graph 的类节点（`BaseNode` 子类）暂不支持。
- `h.ai` 默认返回文本，`output=Model` 时返回校验后的 pydantic 实例。prompt 支持 `{state.x}` / `{inputs}` 占位符，也可以是接收 `NodeContext` 的函数。
- 连线使用 `h.edge_from(...).to(...)`、`h.match(type)`、`h.start_node` / `h.end_node`、`h.node(id)`。
- `NodeContext`：`state`、`inputs`、`run_id`、`attempt_id`、`usage`、`artifact()`、`emit()`、`ask()` / `aask()`。`ask` 支持 `model`、`output`、`provider`、`instructions`、`thinking_level`、`skills`、`session`；配置优先级为 调用处 > `[nodes.<id>]` > 全局默认，缺模型时抛 `HarnessError`。
- `session=True` 按 `(run_id, node_id)` 复用 `Agent`，只在同一个 run 内共享多轮上下文；rerun 产生新 `run_id`，会新建会话。
- `h.run()` 同步执行（内部 `asyncio.run`），`h.arun()` 异步；`h.rerun()` 原地重试失败节点或从指定节点创建子 run；`h.serve()` 起本地 UI；`h.on_event` 接收 `attempt_started` / `attempt_messages` / `attempt_finished` / `attempt_event` / `run_finished` 事件。
- 同一 harness 的节点共享一个 sidecar 进程，`h.close()` 关闭该进程与存储。

## 6. 配置（`pi2py.harness.config`）

`HarnessSettings` 使用 pydantic-settings，优先级从高到低：显式构造参数 > `PI2PY_*` 环境变量 > `.env` > 当前目录 `pi2py.toml`。

```toml
db_path = "runs.db"
blob_dir = ".pi2py/blobs"
model = "provider/model"
thinking_level = "medium"
run_timeout = 600

[providers.prov-name]
api = "openai-completions"
base_url = "https://…"
api_key = "${PROVIDER_API_KEY}"

[nodes.score]
model = "provider/other"
thinking_level = "high"
skills = ["/path/to/skills"]   # 节点级 skills；当前全局 skills 字段未接入
mcp_servers = []              # 覆盖全局列表；空列表表示不接 MCP
```

- `providers` 是有类型的 `Provider` 字典，启动时校验；`[providers.<id>]` 的键默认作为 provider id。
- `[nodes.<id>]` 可覆盖 `model`、`provider`、`instructions`、`skills`、`thinking_level`、`run_timeout`、`session`、`mcp_servers`。
- `pi2py.toml` 的 `[providers...]` 是 `Provider` 配置；全局 `skills` 字段目前尚未传入 AI 节点。

## 7. 当前范围与限制

- 工具只支持 MCP server；不支持把普通 Python 函数自动包成 MCP server，也不支持 sidecar 反向调用 Python 函数。
- 节点只支持函数（`fn(ctx)`），不支持 pydantic-graph `BaseNode` 子类节点。
- 存储为单机 SQLite；暂不支持分布式 / 多机执行。
- 流式事件实时转发给 UI，但只把整理后的最终消息作为 `messages` 产物入库，不做 token 级事件表。
