# Harness：图编排与可视化

`pi2py.harness` 用 [pydantic-graph](https://ai.pydantic.dev/kb/agents/graph/) 2.x 把多个节点编成一张图：节点可以是 **AI 节点**（一个 prompt + 模型），也可以是 **函数节点**（你自己的 Python）。每次执行（run）连同每个节点的输入、输出、模型、token 用量都留在内存里（`h.runs()`），`h.serve()` 把它们画成一张会实时高亮运行节点的图。

```bash
uv run python examples/harness_demo.py
```

## 最小闭环

```python
from pydantic import BaseModel
from pi2py.harness import Harness, HarnessSettings, NodeContext


class State(BaseModel):
    topic: str = ""


h = Harness(
    state_type=State, output_type=str, name="essay", settings=HarnessSettings(model="prov/m")
)


@h.step
def collect(ctx: NodeContext[State]) -> str:
    return "raw notes"


draft = h.ai("draft", "Write a short piece about {state.topic}, using: {inputs}")
polish = h.ai("polish", "Tighten this text:\n{inputs}", thinking_level="low")

h.add(
    h.edge_from(h.start_node).to(collect),
    h.edge_from(collect).to(draft),
    h.edge_from(draft).to(polish),
    h.edge_from(polish).to(h.end_node),
)

result = await h.run()  # → Run(id, status, output, error, attempts)
print(result.output)
```

- `h.step` 把 `fn(ctx)` 注册为函数节点，可以是同步或 `async` 函数。
- `h.ai(id, prompt, …)` 是 AI 节点，返回模型回复的文本（传 `output=SomeModel` 时返回校验后的实例）。`prompt` 里的 `{state.x}` 和 `{inputs}` 在执行时用 `str.format` 填充，`inputs` 是上游节点的输出；`prompt` 也可以是接收 `NodeContext` 的函数。
- 节点 id 默认取函数名；用 `@h.step(node_id=…)` 或 `h.ai("id", …)` 指定。
- 连线用 pydantic-graph 的构建器：`h.edge_from(a, b).to(c)`、`h.match(SomeType)`（按上游返回值类型分支）、`h.start_node` / `h.end_node`；`h.node("id")` 取已注册的节点。
- `await h.run(inputs, state=…)` 执行并返回 `Run`：状态、输出、错误和每次尝试。`state` 是跨节点共享的 pydantic 模型。节点抛出的异常原样冒泡，这次 run 记为 `failed`，错误在 `run.error`。

## 在函数节点里调模型

函数节点里也能调模型，这次调用同样被记录（用量累加到当前节点，消息实时推送到网页端）：

```python
@h.step
async def summarise(ctx: NodeContext[State]) -> str:
    reply = await ctx.ask(f"Summarise: {ctx.inputs}", model="prov/other")
    return reply.content


async def score(ctx: NodeContext[State]) -> int:
    reply = await ctx.ask(f"Rate 1-5: {ctx.inputs}", output=Rating)
    return reply.structured_output.score  # output= 时得到 pydantic 实例
```

`ctx.ask(…)` 是协程，只能在 `async` 函数节点里 `await`。模型按 **调用处参数 > `[nodes.<id>]` 的设置 > 全局默认** 解析；三处都没有时抛 `HarnessError`。

`ctx.emit({...})` 向 `h.on_event` 和网页端发一条进度事件。

## 配置（pydantic-settings）

`HarnessSettings` 的来源优先级：构造参数 > 环境变量（前缀 `PI2PY_`）> `.env` > 当前目录的 `pi2py.toml`。

```toml
# pi2py.toml
model = "dianxian-note/dots3-note-prev"   # AI 节点的默认模型
# 全局 skills 字段当前尚未接入节点；请在 [nodes.<id>] 下配置

[providers.dianxian-note]   # 键即 provider id；api 默认 openai-completions
base_url = "https://..."
api_key = "${DIANXIAN_API_KEY}"

[nodes.polish]              # 按节点 id 覆盖
model = "dianxian-note/dots3-note-prev"
thinking_level = "low"
skills = ["/path/to/skills"]  # 该节点可用的 skills；不写则没有
```

`[nodes.<id>]` 可覆盖 `model`、`provider`、`instructions`、`skills`、`thinking_level`、`run_timeout`、`session`、`mcp_servers`。也可以直接传值：`HarnessSettings(model=…, providers={"dianxian-note": {"apiKey": "…"}})`。

`skills` 目前只认节点级配置；未配置的 AI 节点没有 skills。`session = true` 在同一个 run 内为同一节点复用 `Agent`（多次调用共享对话）；不同的 run 各自新建会话。

### MCP 工具（含浏览器）

AI 节点可用的 MCP server 写在全局 `mcp_servers`；`[nodes.<id>]` 里的 `mcp_servers` 按节点整体替换它，写 `mcp_servers = []` 则该节点不接任何 server。字段含义见 [工具：MCP](tools-mcp.md)。

```toml
[[mcp_servers]]              # 所有 AI 节点可用
url = "https://mcp.example/mcp"

[[nodes.browse.mcp_servers]] # 只给 browse 节点，替换上面的
command = "npx"
args = ["-y", "chrome-devtools-mcp@latest", "--user-data-dir", "/abs/path/browser-profile"]  # 绝对路径
tool_prefix = "browser"
```

浏览器就是这样接入的：pi2py 不绑定浏览器实现，`--user-data-dir` 指向固定目录即可保留登录状态（详见 [工具：MCP](tools-mcp.md#%E6%B5%8F%E8%A7%88%E5%99%A8)）。

## 运行记录

```python
h.runs()      # 所有 run：id、状态、输出、错误、每次尝试
run.attempts  # 一次 run 里的每次节点尝试（按 seq）：节点、状态、输入、输出、模型、用量、耗时
```

记录只在内存里，harness 不写任何文件。

## 节点缓存

给 `Harness` 传 `cache=`，节点就按 **节点 id、输入、状态、模型** 命中缓存：命中时不执行节点、不调模型，这次尝试记为 `skipped`，终端打印 `· draft skipped (cache)`，网页端显示为灰色。缓存怎么存由你决定，实现 `load` / `save` 两个方法（`Cache` 协议）即可：

```python
import json
from pathlib import Path

from pi2py.harness import Cache, NodeKey


class FileCache:
    """一个节点键一个 JSON 文件。"""

    def __init__(self, dir: Path) -> None:
        self.dir = dir

    def load(self, key: NodeKey):  # 返回 None 表示未命中；输出为 None 的节点不缓存
        path = self.dir / f"{key.digest}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def save(self, key: NodeKey, output) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / f"{key.digest}.json").write_text(json.dumps(output), encoding="utf-8")


h = Harness(state_type=State, output_type=str, cache=FileCache(Path(".cache")))
```

完整示例见 `examples/harness_demo.py`。

## 可视化

```python
srv = h.serve(port=8765)  # 或 with h.serve() as (url, events): …，port=0 取空闲端口
print(srv.url)  # 浏览器打开：图 + 当前 run 的节点尝试 + 历史 run
```

页面把 `h.render()` 的 mermaid 图画出来：运行中的节点高亮为蓝色，完成的为绿色，失败的为红色；右侧是节点尝试（状态、模型、用量、耗时）和运行记录，通过 `/api/events`（SSE）实时刷新。历史 run 可以在页面上切换。

点击图里的节点（或节点尝试表的一行，或直接打开 `#<节点 id>`）会在右侧显示该节点最近一次尝试的消息：思考过程折叠、正文按 markdown 渲染、每次工具调用的参数和结果（长结果折叠），运行中的节点实时流式输出。

页面是 `ui/` 下的 React + Ant Design + mermaid.js 应用，构建产物随仓库和 wheel 分发，`h.serve()` 开箱即用；只有改动 `ui/` 时才需要重新构建：

```bash
cd ui && yarn && yarn build      # 输出到 src/pi2py/harness/ui/dist
cd ui && yarn dev                # 开发时热更新，/api 代理到 127.0.0.1:8765
```

不想用网页也可以直接拿数据：`/api/graph`、`/api/runs`（每个 run 带它的 `attempts`）、`/api/events`。或者在 Python 里设置 `h.on_event = callback`，回调收到 `attempt_started` / `attempt_messages` / `attempt_finished` / `run_finished` 字典。

### 消息记录与终端输出

AI 节点默认以流式方式调用模型，整理后的消息（去掉签名等细节）作为 `attempt_messages` 事件实时推送，网页端据此还原对话；`ask(..., output=Schema)` 需要结构化输出时走非流式调用，消息同样推送。函数节点没有消息，只有输入和输出。

```python
await h.run(verbose=True)  # 终端里逐步打印：节点开始、思考、正文、工具调用与结果、节点完成
```

`verbose` 只影响这一次 run；不传时终端保持安静，网页端仍能实时看到。

## 限制

- 节点是函数（`fn(ctx)`）；pydantic-graph 的类节点（`BaseNode` 子类）暂不支持。
- 同一时刻一个 harness 只跑一个 run；并发节点共享 harness 的一个 sidecar 进程。
- 运行记录只在内存里，进程结束即消失；需要持久化请自己从 `h.runs()` 取。
