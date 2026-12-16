# pi2py 重设计：从 sidecar 到 harness

> 状态：已实施。L3 后来又改了一版（见第 2 节）：不再仿 agno，`Agent` 对象本身就是一段对话——`prompt()` 返回 `Reply`，`Session` 与 `persist_session` 已删除，默认共用一个 sidecar 进程。

## 0. 目标与分层

- 一张 pydantic-graph 图里混排 AI 节点和普通函数节点；每次节点执行、状态快照、产物都入库；可以从任意节点重跑并保留完整血缘。
- 桥接层给 harness 一个够用的 agent：结构化输出、轻量的 provider 配置、带类型的用量、对话由 agent 对象自己持有。

```
L4  harness   图编排 · 记录 · 重跑 · 血缘            pi2py.harness
L3  agent     Agent / Reply / AgentEvent / Usage     pi2py.agent
L2  model     Provider / ModelRef / ModelRegistry       pi2py.model   (新)
L1  transport PiProcess / AsyncPiProcess / 进程复用     pi2py.transport
L0  sidecar   Node 子进程，JSON 行协议                 src/pi2py/node/sidecar.mjs
```

依赖只允许向下：harness → agent → model → transport。harness 不再自己拼 provider 字典或合并用量。

## 1. L2 模型层（新增 `pi2py.model`）

```python
class Provider(BaseModel):
    id: str
    api: Literal["openai-completions", "anthropic-messages", "google-generative-ai", ...]
    base_url: str | None = None
    api_key: str | None = None          # 支持 ${VAR}，构造后即展开；引用缺失变量时报错
    models: list[ModelInfo] = []
    headers: dict[str, str] = {}
    session_header: str | None = None

class ModelRef(BaseModel):
    provider: str            # "dianxian-note"
    id: str                  # "dots3-note-prev"

class ModelRegistry:
    @classmethod
    def from_pi_config(cls, path: Path | None = None) -> Self   # 默认 ~/.pi/agent/models.json，可用 PI2PY_MODELS_FILE 覆盖
    @classmethod
    def from_settings(cls, providers: Mapping[str, ProviderLike]) -> Self
    def resolve(self, spec: str | ModelRef) -> tuple[Provider, ModelInfo]   # "provider/model" 或 "model"（唯一匹配）
```

- `HarnessSettings` 里的 `providers` 字段改为 `dict[str, Provider]`，启动时校验，不再等 sidecar 报错。
- 解析顺序：内联 `Provider` > settings 里的 `providers` > pi 的 `models.json`。于是 `Agent(model="dots3-note-prev")` 单独可用。

## 2. L3 Agent 门面（改 `pi2py.agent`）

```python
agent = Agent(
    model="dots3-note-prev",
    instructions="...",
    skills=[...],
    mcp_servers=[...],
    thinking_level="medium",
    registry=ModelRegistry.default(),
)

out = agent.prompt("…", output_schema=Summary)  # -> Reply；对话记在 agent 里，下一轮自动带上
out.content
out.structured_output  # Summary 实例
out.usage  # Usage(input_tokens=…, output_tokens=…, cache_read_tokens=…, cost=…)
out.messages
out.new_messages
out.elapsed_ms  # 到本轮为止的对话 / 本轮新增

for ev in agent.stream("…"):  # -> EventStream（迭代 AgentEvent），排空后 .output 即 Reply
    ev.delta
    ev.thinking_delta
    ev.tool_calls

agent.steer("换个角度")
agent.continue_run()
agent.reset()
```

- `Agent` 对象就是一段对话，不是无状态的调用器：`agent.messages` 保存对话，每次请求原样发给 sidecar（`sessionId` 固定为 agent 的 id），回复再原样带回来。没有 `Session`、没有 `persist_session` 开关；要新话题就 `reset()` 或新建 agent。
- `prompt(input)` 只返回 `Reply`；流式单独走 `stream()`。类型名：`RunOutput` → `Reply`，`RunEvent` → `AgentEvent`，`RunStream` → `EventStream`，`RunError` → `AgentError`（带 `status_code`、`provider_message`）。`print_response()` 并入 `EventStream.print()`。
- `prompt(input, skill=...)` 取代 `run_skill`：把某个 SKILL.md 的正文强制注入这一轮。
- 不传 `process` 的 agent 共用进程级的一个 sidecar（`shared_process()` / `shared_async_process()`，首次使用时启动，解释器退出时关闭）；`Agent` 不再是上下文管理器，也没有 `close()`。
- 结构化输出的实现：请求时把 `output_schema` 的 JSON Schema 附到 system prompt，Python 侧抽取 JSON（裸文本或 \`\`\`json 围栏）、pydantic 校验，失败则把校验错误作为下一轮发回重试，最多 `structured_retries`（默认 2）次；仍失败抛 `StructuredOutputError`。重试轮都在对话里。sidecar 协议只去掉 `persistSession`、固定使用 `sessionId`。

## 3. L0/L1 sidecar 与传输（小改）

- 新增 `agent.abort`：取消正在进行的 `agent.run`（harness 取消、超时需要）。
- `agent.run` 请求增加可选 `metadata: dict`，原样回显在响应里（用于把 harness 的 `run_id/attempt_id` 写进审计日志）。
- `PiProcess` 增加 `request_many` 的并发安全说明：同一进程的多个请求按 id 复用，harness 并发节点共享一个 sidecar。
- Python 函数工具（sidecar 反向调用 Python）不在本轮范围，记录为后续项。

## 4. 存储（重写 `harness/db.py`）

核心变化：**执行记录与尝试分离**，重跑不覆盖历史。

```sql
runs      (id, graph, status, inputs, output, error, parent_run_id, from_node, created_at, finished_at)
attempts  (id, run_id, seq, node_id, status, inputs, state_before, output, error, usage, model,
           started_at, finished_at, parent_attempt_id)      -- UNIQUE(run_id, seq)
blobs     (sha256, media_type, size, content)               -- 内容寻址，同一产物只存一份
artifacts (attempt_id, name, blob_sha256)                   -- UNIQUE(attempt_id, name)
```

- `attempts.parent_attempt_id`：重跑时上游节点不重算，而是新建一条 **copied** 状态的 attempt 指向原 attempt，血缘不断。
- `RunStore` 提供：`create_run / start_attempt / finish_attempt / copy_attempt / save_artifact / get_run / list_attempts / lineage / list_runs`，全部在一个事务里提交节点结果，进程崩溃后库里的状态是自洽的。
- 大产物（阈值默认 1 MiB）写到 `blob_dir`，`blobs.content` 改存文件路径，避免数据库膨胀。

## 5. 图编排（重写 `harness/graph.py`）

```python
class State(BaseModel):
    topic: str = ""
    draft: str = ""

h = Harness(state_type=State, output_type=Report, name="essay", store="runs.db")

@h.step                                        # 函数节点
def collect(ctx) -> str:
    ctx.artifact("notes.txt", f"notes on {ctx.state.topic}")
    return "raw notes"

draft = h.ai("draft", "Write about {inputs}", output=str, model="dots3-note-prev")
score = h.ai("score", "Rate the draft", output=Score)      # 结构化输出，下游拿到 Score 实例

@h.step
def decide(ctx) -> Literal["draft", "finish"]:
    return "draft" if ctx.inputs.total < 8 else "finish"

h.add(h.start → collect → draft → score → decide)
h.add(decide.match("draft") → draft, decide.match("finish") → h.end)

result = h.run(State(topic="graph db"))        # result.output: Report；result.run_id
```

- 节点两种写法：`@h.step` 装饰 `fn(ctx)`（保留），或继承 `Step[State, Out]` / `AIStep`（pydantic-graph 原生 `BaseNode`，类型更准，推荐用于复杂节点）。两者都会被记录。
- `NodeContext`：`state`、`inputs`、`deps`、`run_id`、`attempt_id`、`artifact(name, content, media_type)`、`ask(text, **model_overrides) -> Reply`（直接调模型，用于函数节点内部）。
- 配置解析顺序统一为：调用处参数 > `settings.nodes[node_id]` > settings 全局默认。`Provider` 在 L2 已校验，harness 不再处理。
- 默认每个 AI 节点是无状态的单轮调用（可复现）；需要多轮共享上下文时在 `h.ai(..., session=True)`：同一 run 血缘（同一 `run_id`）内该节点复用一个 `Agent`，节点之间通过它记得彼此的轮次。
- 并发节点共享 harness 的一个 sidecar 进程；`h.close()` 关闭。

### 重跑

```python
h.rerun(run_id)  # 从失败的节点重试（同一 run，新 attempt）
h.rerun(run_id, from_node="draft")  # 新 run：parent_run_id=原 run，"draft" 之前的 attempt 复制引用
h.rerun(
    run_id,
    from_node="draft",
    patch_state={"topic": "…"},
    patch_inputs="…",
    set_model={"draft": "gpt-5"},
)
h.lineage(run_id)  # 每个节点这次的结果来自哪次尝试
```

- 用 pydantic-graph 的 `graph.run(start_node=...)` 从指定节点进入，初始 state 取自该节点原 attempt 的 `state_before`，inputs 取原 `inputs`（可 patch）。
- 被跳过的上游节点不执行，它们的输出通过复制 attempt 对下游可见（`ctx.inputs` 读的是复制记录），所以 `from_node` 的下游语义与原 run 完全一致。
- `set_model` 用于「换个模型重跑这一步」；`patch_*` 用于修输入。重跑记录新 run 的 `from_node`，`h.runs()` 能看出哪些 run 是重跑。

## 6. 配置（`harness/config.py`，pydantic-settings）

```toml
# pi2py.toml（或 .env，前缀 PI2PY_）
db_path = "runs.db"
blob_dir = ".pi2py/blobs"
model = "dots3-note-prev"
provider = "dianxian-note"
thinking_level = "medium"
run_timeout = 600

[nodes.score]
model = "gpt-5"
thinking_level = "high"

[providers.dianxian-note]
api = "openai-completions"
base_url = "https://…"
api_key = "${DIANXIAN_API_KEY}"
```

- 两层：全局默认 + 节点覆盖；文件 > 环境变量 > 代码内 `settings` 参数（pydantic-settings 的 `settings_customise_sources`）。
- `providers` 改为有类型的 `Provider`，启动即校验。

## 7. 实施顺序

1. L2 `pi2py.model`：`Provider` / `ModelRef` / `ModelRegistry`，`${VAR}` 展开，`models.json` 读取。单测覆盖解析与报错。
1. L3 门面改造：`prompt` / `stream` 分离、对话归 agent 所有、`Usage`、`output_schema`、`AgentError`；同步与异步两套保持共用 `_AgentCore`。
1. sidecar `agent.abort` + `metadata` 回显。
1. 存储重写：attempts / blobs / artifacts 三张表与复制语义。
1. 图编排重写：`Step` / `AIStep` 基类、`NodeContext` 收口、重跑与血缘。
1. 文档与示例：`docs/harness.md`、`examples/harness_demo.py` 更新；桥接层 README 同步。

## 8. 不在本轮范围

- Python 函数工具（sidecar 反向调用）。
- 分布式 / 多机执行；存储只做 SQLite 单机。
- 流式增量入库（token 级事件表），先只存最终结果。
