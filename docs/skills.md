# Skills

pi 的 skill 是「按需加载的专门指令」：启动时只把每个 skill 的 name / description / location 列进 system prompt，模型发现任务匹配某条 description 时，自己用 `read_skill` 工具把 SKILL.md 读进来。pi2py 移植了这套机制，不再把 SKILL.md 正文硬塞进提示词。

## 用法

```python
from pi2py import Agent

agent = Agent(
    model="provider/model",
    skills=["/path/to/skills-dir"],  # 目录或单个 .md 都行
    # include_default_skills=True,       # 额外扫描下面的标准位置
)
await agent.prompt("帮我检查这个 .weft 文件")  # 模型自己决定 read_skill 加载
```

`include_default_skills=True` 追加扫描 pi 的标准位置（存在才扫）：`~/.pi/agent/skills`、`~/.agents/skills`，以及当前目录下的 `.pi/skills`、`.agents/skills`。显式传入的路径优先于默认位置，方便测试与临时覆盖。

Harness 里由 `[nodes.<id>] skills` 指定每个 AI 节点的 skills（见 [Harness](harness.md)）；未配置则该节点没有 skills。全局 `HarnessSettings.skills` 字段目前尚未接入 AI 节点。

## 发现规则

- 目录里有 `SKILL.md` → 整个目录是一个 skill（不再向内递归）；
- 没有 `SKILL.md` 的目录 → 其直接 `.md` 子文件各算一个 skill，子目录继续递归；
- frontmatter 必须有 `description`（≤ 1024 字符）才会被列出，没有的静默跳过；`SKILL.md` 缺 description 会记一条 warning 日志（logger `pi2py.skills`）；
- `name` 取 frontmatter，缺省用父目录名；名字冲突时保留先发现的那个；
- `disable-model-invocation: true` 的 skill 不进提示块，模型看不到，只能用 `prompt(input, skill=...)` 显式注入。

## 强制注入单轮

```python
await agent.prompt("检查这个 .weft 文件", skill="/path/to/SKILL.md")
```

把该 SKILL.md 的正文追加到这一轮的 instructions 后面，只影响这一轮，不需要事先在 `skills=` 里注册。

## 工作原理

- 发现与解析在 Python 侧（`pi2py.skills`，`load_skills()` / `load_skill()`），frontmatter 用平铺的 `key: value` 解析，不依赖 pyyaml。
- skill 列表随 `agent.run` 发给 sidecar，sidecar 把 `<available_skills>` 提示块（每个 skill 的 name / description / location）拼在 instructions 后面。
- sidecar 注册内置的 `read_skill` 工具，只允许读已注册的 skill 文件或其所在目录内的路径（多文件 skill 可用相对路径），不会把任意文件读权限交给模型。
- 每个 `agent.run` 都按本次 payload 的 `skills` 新建 pi Agent：skills 在 `Agent` 构造时确定，之后每轮沿用；未传 `skills` 就没有 `read_skill` 工具。`prompt(input, skill=...)` 只把正文追加到这一轮 instructions，不改变已注册的 skills。

## 与 pi 的差异

| 项 | pi | pi2py |
| --- | --- | --- |
| 默认位置 | 向上走到仓库根找 `.agents/skills` | 只扫当前目录（不向上走） |
| 显式路径 vs 默认位置 | 默认位置赢 | 显式路径优先 |
| frontmatter 解析 | `yaml` 包 | 平铺 `key: value` 子集（带引号剥离） |
| 加载工具 | 通用 read 工具 | 专用 `read_skill`（作用域受限） |
