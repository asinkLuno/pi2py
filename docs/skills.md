# Skills（原生机制）

pi 的 skills 是"按需加载的专门指令"：启动时只把每个 skill 的 name/description/location 列进系统提示，模型在任务匹配某条 description 时自己用工具把 SKILL.md 读进来。pi2py 移植了这套机制（`Agent(skills=...)` / `AsyncAgent`），不再把 SKILL.md 正文硬塞进提示词。

## 用户侧写法

```python
from pi2py import Agent

agent = Agent(
    model=...,
    provider=...,
    skills=["/path/to/skills-dir"],  # 目录或单个 .md 都行
    # include_default_skills=True,           # 额外扫描标准位置
)
agent.run("帮我检查这个 .weft 文件")  # 模型自己 read_skill 加载
```

扫描规则（与 pi 一致）：

- 目录里有 `SKILL.md` → 整个目录是一个 skill（不再向内递归）；
- 没有 `SKILL.md` 的目录 → 其**直接** `.md` 子文件各算一个 skill，子目录继续递归找 `SKILL.md`；
- frontmatter 必须有 `description`（≤1024 字符）才会被列出，没有的静默跳过（`SKILL.md` 缺 description 会 stderr 告警）；
- `name` 取 frontmatter，缺省用父目录名；名字冲突时保留先发现的那个；
- `disable-model-invocation: true` 的 skill 不进提示块，只能走 `run_skill()` 显式注入。

## include_default_skills

`include_default_skills=True` 在显式路径之外追加标准位置：`~/.pi/agent/skills`、`~/.agents/skills`、以及 cwd 下的 `.pi/skills`、`.agents/skills`（存在才扫）。与 pi 的差异：pi2py 里**显式传入的路径优先于默认位置**（pi 是默认位置赢），显式优于隐式，方便测试与临时覆盖。

## 实现要点（已落地）

- 发现在 Python 侧（`pi2py.skills`）：`Skill` dataclass（name/description/file_path/base_dir）→ payload（camelCase）随 `agent.run` 发给 sidecar；frontmatter 用最小平铺 `key: value` 解析器（不引 pyyaml）。
- sidecar 收到 `skills[]` 后做两件事：
  - 把 pi 原版的 `<available_skills>` 提示块（每个 skill 的 name/description/location，XML 转义）拼在 `instructions` 后面进 systemPrompt；
  - 注册内置 `read_skill` 工具：只允许读已注册的 skill 文件或其 `baseDir` 内的路径（多文件 skill 可用相对路径），越界抛错，不把任意文件读权限漏给模型。
- 居住会话（`persist_session`）沿用 `mcpServers[]` 的 tools 整体替换语义：显式 `skills[]` 会带上 read_skill，不传则保留会话原有工具。
- `Agent.run_skill()` 保留，仍是把正文强制注入单次运行的显式路径（对 `disable-model-invocation` 的 skill 是唯一入口）。

## 与 pi 的差异

| 项 | pi | pi2py |
| ---------------- | --------------------------------- | ------------------------------------ |
| 发现位置 | 向上走到仓库根找 `.agents/skills` | 只扫 cwd（不向上走） |
| 显式 vs 默认 | 默认位置赢 | 显式路径优先 |
| frontmatter 解析 | `yaml` 包 | 平铺 `key: value` 子集（带引号剥离） |
| 加载工具 | 通用 read 工具 | 专用 `read_skill`（作用域受限） |
