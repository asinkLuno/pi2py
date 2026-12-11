# 流程编排：pydantic-graph

> 决策：编排走 [pydantic-graph](https://ai.pydantic.dev/graph/)，可视化只要**静态**的 Mermaid。不引入 LangSmith 账号、不跑前端服务、不加 `langgraph.json`。

## 为什么是它

- **零运行时**：不进 Pydantic AI 的 agent 循环，只是类型注解驱动的图执行器，`pydantic-graph` 本体 + `logfire-api` 就够，和 pi2py 现有的「薄封装」定位一致。
- **图就是代码**：边不单独声明，而是节点的 `run` 返回注解（`-> Code | End[str]`）。静态分析、IDE 跳转、重构都不失真——这正是手写 YAML/JSON 流程图做不到的。
- **静态可视化够用**：`graph.render()` 直接吐 Mermaid `stateDiagram-v2`，塞进 Markdown 就能在 GitHub / mkdocs material / 任意 Mermaid 查看器里看。要运行时调试界面（时间轴、状态回放）那是 Burr / LangGraph Studio 的活，本方案不承诺。
- **安装是可选的**：`pydantic-graph` 放在 `pi2py[flow]` extra 里，不写 flow 的用法完全不下载它。

```bash
uv add "pi2py[flow]"
```

## 一个节点 = 一次 `Agent.run`

节点用 pydantic-graph 自己的 `BaseNode` 写，pi 调用用 `ask()`：

```python
from pi2py.flow import Flow, PiDeps, ask
from pydantic import BaseModel
from pydantic_graph import BaseNode, End


class Draft(BaseModel):
    task: str
    plan: str = ""


class Plan(BaseNode[Draft, PiDeps, str]):
    """architect：拆任务、出方案"""

    async def run(self, ctx) -> "Code":
        ctx.state.plan = ask(
            ctx,
            f"任务：{ctx.state.task}，给出 3 步内的方案",
            instructions="你是架构师，只输出方案。",
            name="plan",
        ).content
        return Code()


flow = Flow(state_type=Draft, output_type=str, name="plan-code")
flow.add(Plan, Code, Review)  # 第一个是入口节点
print(flow.render())  # Mermaid 文本
code = flow.run(
    Draft(task="写一个按天切分 JSONL 的函数"),
    deps=PiDeps(model="dots3-note-prev", provider=PROVIDER),
)
```

`ask(ctx, prompt, ...)` 的参数全部可选，缺省回落到 `PiDeps`：`instructions`、`skills`（原生 skill 发现，见 framework 文档）、`include_default_skills`（同时扫描 `~/.pi/agent/skills` 等标准位置）、`name`（审计日志里的名字，建议每节点给一个）、`model`/`provider`（单个节点换模型）、`thinking_level`、`mcp_servers`、`audit_dir`。返回的是 `Agent.run()` 的 `RunOutput`——`content`、`usage`、`messages` 都在，怎么折进 `ctx.state` 由节点决定。

`Flow` 只做三件 pydantic-graph 不管的事：

| 方法 | 作用 |
| --- | --- |
| `add(*nodes)` | 注册节点，**第一个**是入口 |
| `render(title=..., path=..., direction=...)` | 出 Mermaid；给 `path` 时写文件（`.mmd`），`direction` 支持 `TB`/`LR`/`RL`/`BT` |
| `run(state, deps=..., verbose=True, entry=None)` | 同步跑到底，返回 `End` 的数据；`entry=Node()` 从这一步接着跑，前面的节点跳过 |

## 共享 sidecar

一个 `PiProcess` 是一条 JSONL 通道，`Flow.run` 只建一个：`deps.process` 为空时它自己 spawn、结束后关闭；传了就尊重调用方（谁传谁负责关）。每个节点新建 `Agent` 很便宜（sidecar 里每次 run 本来就是新建 agent），**别每个节点 `PiProcess()`**——那是每次几十到几百毫秒的 Node 冷启动。

代价是同一时刻只有一个请求在飞：pydantic-graph 的顺序节点天然没问题，将来做 fan-out/`Join` 并行时，节点里的模型调用会排成队。要真并行就得给每个并行分支一条 `PiProcess`，届时再在 `ask()` 上加。

## 运行时的样子

```text
▸ Plan 12.4s
▸ Code 41.0s
▸ Review 8.7s
```

`▸ 名字` 带 spinner 一直转到该节点结束，名字后面是耗时；`verbose=False` 静音。这行日志来自 `Flow.run` 自己按 task 步进（`graph.iter()` + `run.next()`），不是 pydantic-graph 的埋点——一个 flow 大半时间在等模型，不打印就跟卡死一样。

## 两层参数配置与 Session 记录

不同节点可以指定不同模型与推理档位，且业务节点代码不用动。两层优先级从低到高：
flow 级（`PiDeps` 字段）→ 节点级（`[nodes.<Name>]` 或 `PiDeps.node_configs`）；
`ask()` 的显式参数最高。

```toml
# pi2py.toml
[flow]
name = "plan-code-review"
max_rounds = 2
session_dir = "logs/sessions"

[providers.dianxian-note]
baseUrl = "https://api.example.com/v1"

[nodes.Review]
provider = "dianxian-note"
model = "dots3-note-fast"
thinking_level = "low"
```

`PiDeps(node_configs={"Review": NodeConfig(model="dots3-note-fast", thinking_level="low")})`
等价于 `[nodes.Review]`。`[providers.<id>]` 定义命名 provider（pi 的 models.json 结构），
节点里 `provider = "<id>"` 在加载时解析成完整配置，未知 id 与非法 `thinking_level`
都在加载时报 `ValueError`。

`session_dir` 设置后每次运行追加写一个独立 `.jsonl`
（`<时间戳>_<流程名>_<6位hex>.jsonl`）：第 1 行会话头、每节点一行 `step`
（生效配置、耗时、Token、跳转边，`status=error` 时带异常信息）、最后在 `finally`
里保证写出的 `session_end` 汇总。**密钥字段（apiKey 等）绝不落盘**。

离线复盘用 CLI：

```bash
pi2py sessions                       # 最近会话列表（Rich 表格）
pi2py inspect <session_id_or_path>   # 总耗时/Token/瓶颈节点 + 节点占比条 + 步骤树
pi2py inspect <file> --full          # 展开每步的 prompt / output
pi2py inspect <file> --json          # 原始 JSONL 输出
```

`PiDeps.on_step` 回调拿到每条 step 记录（dict），可自行转发到监控管道。

## 已知边界

- **循环要自己设上限**：`Review` 打回 `Code` 的边是合法图，没有「不收敛就报错」这回事。示例里用 `MAX_ROUNDS` 兜底。
- **状态没有持久化**：`state` 就是内存里走完全程的那个 pydantic 模型，进程没了就没了。要断点续跑得自己存 `state` 再重放，或换 Burr/LangGraph。静态可视化 + 内存态是刻意的最小方案。
- **返回注解必须写全**：忘了 `run` 的返回注解 pydantic-graph 会在 `build()` 时抛 `GraphSetupError`；节点只在注解里出现也够（`add_reachable` 会顺着找），但 `add()` 里列全更好读，漏写会被 `GraphValidationError` 抓到「不可达节点」。
- **`from __future__ import annotations`**：示例开头有它，前向引用（`-> Code`，`Code` 写在后面）才不用加引号。没有它就把注解写成字符串 `-> "Code"`。
- **异步边界**：节点是 `async def`，但 `ask()` 是同步阻塞调用——在 pydantic-graph 的顺序执行里这没问题，别在节点里自己 `asyncio.gather` 多个 `ask`，它们会串行。
