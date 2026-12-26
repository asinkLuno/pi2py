# 模型配置

pi2py 自己不维护模型列表：模型由 **provider** 定义，provider 来自 pi 的 `models.json`，或者你在代码里内联。这页讲两种写法的字段、`${VAR}` 展开，以及 `"provider/model"` 怎么被解析；怎么把模型交给 `Agent` 见 [Agent 用法](agent.md)。

## 模型从哪来

`Agent(model=...)` 不传 `provider` / `registry` 时，从 `~/.pi/agent/models.json` 读取，格式是 pi 自己的：

```json
{
  "providers": {
    "dianxian-note": {
      "name": "Diandian Note Prev",
      "baseUrl": "https://note.example/v1",
      "apiKey": "${DIANXIAN_API_KEY}",
      "api": "openai-completions",
      "models": [{ "id": "dots3-note-prev", "reasoning": true, "contextWindow": 128000 }]
    }
  }
}
```

- 文件不存在视为没有任何 provider，用到模型时报 `ModelResolutionError`。
- 根节点不是对象、`providers` 不是对象，构造时抛 `TypeError`。
- 这份文件同时被 pi CLI 使用，两边共用一套 provider。

## 内联 provider

不想依赖本机文件时，把同样结构的字典传给 `Agent(provider=...)`；要注册多个就用 `ModelRegistry`：

```python
from pi2py import Agent, ModelRegistry

PROVIDER = {
    "id": "dianxian-note",
    "baseUrl": "https://note.example/v1",
    "apiKey": "${DIANXIAN_API_KEY}",
    "api": "openai-completions",
    "models": [{"id": "dots3-note-prev", "reasoning": True, "cost": {"input": 0, "output": 0}}],
}

agent = Agent(model="dots3-note-prev", provider=PROVIDER)  # 已指定 provider，model 写裸 id

registry = ModelRegistry({"acme": ACME, "dianxian-note": PROVIDER})
agent = Agent(model="dots3-note-prev", registry=registry)
```

| 字段 | 必填 | 含义 |
| --- | --- | --- |
| `id` | 否 | provider id；`ModelRegistry` 用字典的键补上，内联 `provider=` 时应写明 |
| `baseUrl` | **是** | 所有模型请求发往的 HTTP 端点，空字符串构造时报错 |
| `api` | 否 | 流式协议实现，默认 `"openai-completions"`；Anthropic 用 `"anthropic-messages"`，OpenAI Responses 用 `"openai-responses"` |
| `apiKey` | 否 | 随请求发送的密钥 |
| `headers` | 否 | 额外请求头 |
| `sessionHeader` | 否 | 需要携带会话 id 的请求头名（如 opencode-go 的 `x-opencode-session`） |
| `compat` | 否 | pi-ai 的兼容开关，见下 |
| `models` | 否 | 该 provider 的模型条目；不写则接受任意模型 id，由服务端判断 |
| `name` | 否 | 显示名 |

未列出的字段原样保留并透传给 sidecar。

## `${VAR}` 展开

`baseUrl`、`apiKey`、`headers` 里的字符串都会做 `${VAR}` 替换，值来自进程环境变量。变量未设置时 `Agent` 构造失败并抛 `ModelResolutionError`——在发出任何请求之前。把密钥放进环境变量，不要写进代码或 `models.json`。

## 模型条目

每个 `models` 条目至少有 `id`；pi2py 识别的字段：

| 字段 | 默认 | 含义 |
| --- | --- | --- |
| `id` | — | 模型 id，`"provider/model"` 里的后半段 |
| `reasoning` | `false` | 是否为推理模型。只有 `true` 时 `thinking_level` 才生效，其他模型会被忽略 |
| `cost` | 全 0 | 每百万 token 单价：`input`、`output`、`cacheRead`、`cacheWrite`。`reply.usage.cost` 由它算出，填 0 则恒为 0 |

其余字段（`contextWindow`、`maxTokens`、`input`、`name` 等）pi2py 不解释，原样交给 pi-ai 使用；pi-ai 用 `contextWindow` 判断上下文是否超限、用 `maxTokens` 作为默认输出上限。

## `compat` 开关

pi-ai 按 provider 的差异调整请求格式，这些开关只在服务端与 OpenAI 规范不完全一致时才需要：

| 开关 | 作用 |
| --- | --- |
| `supportsStore` | 是否发送 OpenAI 的 `store` 参数 |
| `supportsDeveloperRole` | 是否把 system 消息映射为 `developer` 角色 |
| `supportsReasoningEffort` | 是否发送 `reasoning_effort` |
| `maxTokensField` | 输出上限字段名，默认 `max_tokens`，部分服务端要求 `max_completion_tokens` |

中转站、代理网关通常需要把前三项设为 `false`，`maxTokensField` 按网关文档填。

## `"provider/model"` 的解析规则

`model` 参数按以下顺序解析，失败都在 `Agent` 构造时抛 `ModelResolutionError`：

传了 `provider=` 时 `model` 就是该 provider 内的模型 id，**不要带 provider 前缀**——写成 `"id/model"` 会报 `not in provider`。只有走 registry（默认的 models.json 或 `registry=`）时才按下面的规则解析：

1. 含 `/`：斜杠前是 provider id，后是模型 id。provider 未注册报 `unknown provider ...; known: [...]`；provider 声明了 `models` 却不含该 id 报 `model ... not in provider ...; available: [...]`。
1. 不含 `/`：在所有 provider 的 `models` 里按 id 查找。找不到报 `no provider offers model ...`；多个 provider 都有同名模型报 `ambiguous`，要求写成 `provider/model`。

报错里的 `known:` / `available:` 列出当前能选的全部模型，排查时先看它。

## 在 Harness 里配置

`HarnessSettings.from_env()` 读取的 `pi2py.toml` 里，`[providers.<id>]` 的键就是 provider id，字段用 snake_case：

```toml
[providers.dianxian-note]
base_url = "https://note.example/v1"
api_key = "${DIANXIAN_API_KEY}"
models = [{ id = "dots3-note-prev", reasoning = true }]
```

节点通过 `model = "dianxian-note/dots3-note-prev"` 选用；细节见 [Harness](harness.md)。
