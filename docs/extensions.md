# 扩展（pi 插件）

pi2py 的 sidecar 能加载 [pi](https://github.com/earendil-works/pi) 的扩展包（通过 pi 的 `ExtensionAPI` 注册工具和生命周期钩子），例如 [`@ff-labs/pi-fff`](https://github.com/dmtrKovalenko/fff)：用 FFF 的索引搜索替换 `find` / `grep`。

```python
from pathlib import Path

from pi2py import Agent

agent = Agent(
    model="provider/model",
    extensions=[Path("~/.pi/agent/npm/node_modules/@ff-labs/pi-fff").expanduser()],
    cwd="/path/to/project",
)
reply = await agent.prompt("找一下 Agent 类在哪里定义")
```

`extensions` 的每一项可以是：

| 路径 | 含义 |
| --- | --- |
| 扩展入口文件 | 直接加载 `.ts` / `.js` 扩展 |
| 包目录（含 `package.json`） | 读取 `package.json` 里的 `pi.extensions` 清单，pi-fff 就是这种 |
| 含 `index.ts` / `index.js` 的目录 | 加载该入口 |

`cwd` 是扩展工具看到的工作目录（`ctx.cwd`，pi-fff 用它索引项目），默认是当前进程目录。路径可以是绝对路径，也可以相对 `cwd`。

## 行为

- **默认加载**：`include_default_extensions=True`（默认）会加载 `~/.pi/agent/npm/node_modules` 下已安装的 `billion-context` 和 `pi-hashline-edit-pro`（未安装则跳过），再加载显式传入的 `extensions`；传 `include_default_extensions=False` 可关闭默认扩展。不会自动读取 `~/.pi/agent/settings.json` 的 packages 或 `~/.pi/agent/extensions`。扩展是本地代码（TypeScript 由 jiti 直接执行），只加载你信任的包。
- **工具合并**：扩展注册的工具进入 `agent.run` 的工具列表；扩展可以按 `defaultActive` / `setActiveTools()` 控制哪些工具对模型可见。与 MCP / `read_skill` 工具同名时扩展优先。`override` 模式的 pi-fff 用 `grep` / `find` 覆盖内置同名工具，pi2py 本身没有内置搜索工具，因此直接生效。
- **生命周期**：每个 `(cwd, extensions 解析后的条目)` 组合在 sidecar 进程里加载一次并复用（索引和插件状态跨轮保留；等价路径写法——相对 / 绝对、`./x` 与 `x`——共享同一份）；首次加载后触发 `session_start`，每轮 `agent.run` 触发 `before_agent_start`，sidecar 退出时触发 `session_shutdown`（`event.reason` 为 `"quit"`）。
- **系统提示**：`before_agent_start` 处理器返回 `{systemPrompt: "..."}` 时，该轮的整个系统提示被替换（pi 的 `forceSystemPrompt` 语义）；基础提示（`Agent(instructions=...)` + skills）只在没有覆盖时使用。
- **失败即停**：显式传入的扩展路径不存在或加载失败时整条 `agent.run` 在模型调用前报错；默认扩展未安装则跳过。
- **路径**：Python 侧会展开 `~`；相对路径按 `cwd` 解析。

## 不支持的部分

扩展的命令（`/fff-mode`、`/fff-health` 等）、`@` 文件补全、状态栏 / 自定义渲染依赖 pi 的交互式 TUI，pi2py 的 headless sidecar 不暴露这些界面；插件提供的工具和上述生命周期钩子可用。`before_agent_start` 返回 `message`（向上下文注入消息）不支持，返回 `systemPrompt` 支持覆盖该轮系统提示。扩展的配置（如 `~/.pi/agent/pi-fff.json`、`PI_FFF_MODE` 环境变量）按插件自己的规则读取。

只想给模型加指令、不需要装扩展包的话，用 [Skills](skills.md) 更轻。
