# Harness：图 + 数据库

`pi2py.harness` 用 [pydantic-graph](https://ai.pydantic.dev/kb/agents/graph/) 2.x 把多个节点编成一张图：节点既可以是 **AI 节点**（一个 prompt + 模型），也可以是 **普通函数节点**（你自己的 Python）。每个节点的执行都会连同输入、执行前的状态快照、输出、模型、token 用量和产物一起写入 SQLite，之后可以 **从指定节点重跑**，并追溯每次执行的上游。

```bash
uv run python examples/harness_demo.py
```

## 最小闭环

```python
from pydantic import BaseModel
from pi2py.harness import Harness, HarnessSettings, NodeContext


class State(BaseModel):
    topic: str = ""


h = Harness(state_type=State, output_type=str, name="essay", settings=HarnessSettings(model="prov/m"))


@h.step
def collect(ctx: NodeContext[State]) -> str:
    ctx.artifact("notes.txt", f"notes on {ctx.state.topic}")  # 产物入库
    return "raw notes"


draft = h.ai("draft", "Write a short piece about {state.topic}, using: {inputs}")
polish = h.ai("polish", "Tighten this text:\n{inputs}", thinking_level="low")

h.add(
    h.edge_from(h.start_node).to(collect),
    h.edge_from(collect).to(draft),
    h.edge_from(draft).to(polish),
    h.edge_from(polish).to(h.end_node),
)

result = h.run()  # → RunResult(run_id, status, output, attempts)
print(result.output)
```

- `h.step` 把 `fn(ctx)` 注册为函数节点，`ctx` 是 `NodeContext`；函数可以是同步或 `async`。
- `h.ai(id, prompt, …)` 是 AI 节点，返回值是模型回复的文本（或结构化对象）。prompt 里的 `{state.x}` 和 `{inputs}` 在执行时用 `str.format` 填充，`inputs` 是上游节点的输出。
- 节点 id 默认取函数名；用 `@h.step(node_id=…)` 或 `h.ai("id", …)` 指定。
- 连线用 pydantic-graph 的构建器：`h.edge_from(a, b).to(c)`、`h.match(SomeType)`（按上游返回值类型分支）、`h.start_node` / `h.end_node`。`h.node("id")` 取已注册的节点。
- `h.run(inputs, state=…)` 同步执行并返回 `RunResult`；`await h.arun(…)` 是异步版本。`state` 是跨节点共享的 pydantic 模型，每个节点执行前都会把它的快照写进记录。

## 在节点里调用模型

函数节点里也能调模型，这次调用同样被记录（用量累加到当前节点，回复存为 `response` 产物）：

```python
@h.step
async def summarise(ctx: NodeContext[State]) -> str:
    reply = await ctx.aask(f"Summarise: {ctx.inputs}", model="prov/other")
    return reply.content
```

`ctx.ask(…)` 是同步版本。模型按 **调用处参数 > `settings.nodes[node_id]` > settings 全局默认** 解析；三处都没有时报 `HarnessError`。

## 配置（pydantic-settings）

`HarnessSettings` 的来源优先级：构造参数 > 环境变量（前缀 `PI2PY_`）> `.env` > `pi2py.toml`。

```toml
# pi2py.toml
db_path = "runs.db"          # 运行记录
blob_dir = "runs-blobs"      # 超过 blob_threshold 的产物落盘目录
model = "dianxian-note/dots3-note-prev"   # AI 节点的默认模型

[providers.dianxian-note]   # 键即 provider id；api 默认 openai-completions
base_url = "https://..."
api_key = "${DIANXIAN_API_KEY}"

[nodes.polish]              # 按节点 id 覆盖
model = "dianxian-note/dots3-note-prev"
thinking_level = "low"
```

也可以直接传字典：`HarnessSettings(model=…, providers={"dianxian-note": {"apiKey": "…"}})`。


### MCP 工具（含浏览器）

AI 节点可用的 MCP server 写在全局 `mcp_servers`；`[nodes.<id>]` 里的 `mcp_servers` 按节点整体替换它，写 `mcp_servers = []` 则该节点不接任何 server。字段含义见 [工具调用：MCP 路线](tools-mcp.md)。

```toml
[[mcp_servers]]              # 所有 AI 节点可用
url = "https://mcp.example/mcp"

[[nodes.browse.mcp_servers]] # 只给 browse 节点，替换上面的
command = "npx"
args = ["-y", "chrome-devtools-mcp@latest", "--user-data-dir", "/abs/path/browser-profile"]  # 绝对路径
tool_prefix = "browser"
```

浏览器推荐放在应用层这样接入，pi2py 自身不绑定浏览器实现。`--user-data-dir` 指向固定目录即可保留登录状态：先用同一个目录手动打开一次浏览器完成登录，例如 `google-chrome --user-data-dir=/abs/path/browser-profile`，之后 agent 就带着这份登录状态工作。要 Firefox 就换成 `@playwright/mcp` 的 `--browser firefox --user-data-dir …`。
## 重跑

```python
first = h.run()
if first.status == "failed":
    h.rerun(first.run_id)                      # 原地重试失败的节点，上游不重跑
again = h.rerun(first.run_id, from_node="polish",
                patch_state={"topic": "other"}, patch_inputs="新的输入",
                set_model={"polish": "prov/other"})
```

- 不带 `from_node`：在 **同一个 run** 里重试最后一个失败的节点。新尝试记录的 `parent_attempt_id` 指向失败的那次，运行重新标记为 `running`。
- 带 `from_node`：创建 **子 run**（`parent_run_id`、`from_node` 记在 runs 表），上游节点的尝试以 `copied` 状态复制过来，然后从该节点开始执行。`patch_state` / `patch_inputs` 覆盖它看到的状态和输入，`set_model` 按节点 id 换模型。
- 重跑恢复的是 **记录下来的** 输入和状态快照，不是重新执行上游；下游所有节点都会再跑一遍。

## 查询记录

```python
h.runs()                    # 所有 run：id、状态、输出、错误、父 run
h.attempts(run_id)          # 一次 run 里的每次节点尝试（按 seq）
h.lineage(run_id)           # 同上，但 copied 尝试解析为它来源的原始尝试
h.artifacts(run_id)         # 产物元数据：节点、名字、sha256、media_type、大小
h.read(artifact)            # 读产物内容（小件在库里，大件在 blob_dir）
```

也可以直接用 SQLite：表 `runs`、`attempts`、`artifacts`、`blobs`，字段见 `pi2py.harness.db`。

## 可视化

```python
srv = h.serve(port=8765)        # 或 with h.serve() as (url, events): …，port=0 取空闲端口
print(srv.url)                  # 浏览器打开：图 + 当前 run 的节点尝试 + 历史 run
```

页面把 `h.render()` 的 mermaid 图画出来，运行中的节点高亮为蓝色，完成的为绿色，失败的为红色，沿用的（重跑时复制的尝试）为灰色；右侧是节点尝试（状态、模型、用量、耗时）和运行记录，通过 `/api/events`（SSE）实时刷新。历史 run 也能在页面上切换查看。

页面是 `ui/` 下的 React + Ant Design + mermaid.js 应用，需要先构建一次（构建产物不进仓库，也不进 wheel）：

```bash
cd ui && yarn && yarn build      # 输出到 src/pi2py/harness/ui/dist
cd ui && yarn dev                # 开发时热更新，/api 代理到 127.0.0.1:8765
```

点击图里的节点（或节点尝试表的一行，或直接打开 `#<节点 id>`）会在右侧显示该节点最近一次尝试的消息：思考过程折叠、正文按 markdown 渲染、每次工具调用的参数和结果（长结果折叠）、运行中的节点实时流式输出。页面地址加 `#write` 这样的节点 id 可以直接打开某个节点。

没构建也不影响 Python 侧：`/api/graph`、`/api/runs`、`/api/runs/<id>/attempts`、`/api/attempts/<id>/messages`、`/api/events` 照常可用。事件也可以在 Python 里拿：`h.on_event = callback`，回调收到 `attempt_started` / `attempt_messages` / `attempt_finished` / `run_finished` 字典。

### 消息记录与终端输出

AI 节点默认以流式方式调用模型，整理后的消息（去掉签名等细节）作为该次尝试的 `messages` 产物入库，`h.messages(attempt_id)` 或 `/api/attempts/<id>/messages` 读取；`ask(..., output=Schema)` 需要结构化输出时走非流式调用，消息同样入库。函数节点没有消息，只有输入 / 输出。

```python
h.run(verbose=True)              # 终端里逐步打印：节点开始、思考、正文、工具调用与结果、节点完成
```

`verbose` 只影响这一次 run（`rerun` 同理），不传时终端保持安静，网页端仍能实时看到。

## 限制

- 节点是函数（`fn(ctx)`）；pydantic-graph 的类节点（`BaseNode` 子类）暂不支持。
- 同一时刻一个 harness 只跑一个 run；并发节点共享 harness 的一个 sidecar 进程。
- 状态和输入必须是 pydantic 模型或可 JSON 序列化的值，重跑靠序列化后的快照恢复。
