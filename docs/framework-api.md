# 框架 API 速查

> 面向二开：两层配置、JSONL Session 协议、`on_step` 回调与 `pi2py` CLI。
> 业务完成判定（打回/结束）完全在应用层的 `BaseNode.run` 返回注解与 `ctx.state` 里，
> 框架不接管，也不做技术级自动重试、不引入任何数据库。

## 配置层（src/pi2py/config.py）

| 名字 | 作用 |
| --- | --- |
| `NodeConfig` | 节点级配置：`provider`（完整 provider dict）/ `model` / `thinking_level`，全部 `None` = 未设置 |
| `FlowConfig` / `load_flow_config(path)` | 解析 `pi2py.toml`（Python 3.13 内置 `tomllib`，零新增依赖）：`[flow]` 全局、`[providers.<id>]` 命名 provider、`[nodes.<Name>]` 节点级；未知键忽略，未知 provider id 与非法 `thinking_level` 报 `ValueError` |

`thinking_level` 白名单：`off` / `minimal` / `low` / `medium` / `high` / `xhigh` / `max`。

## Session 层（src/pi2py/session.py）

| 名字 | 作用 |
| --- | --- |
| `JsonlSessionRecorder(session_dir, flow_name=...)` | 每次运行新建 `<时间戳>_<流程名>_<6hex>.jsonl`，逐行追加（UTF-8、`\n` 结尾），崩溃不破坏历史行 |
| `record_step(...)` | 一行 `step`：节点、轮次、起止时间、`effectiveConfig`、`transition`、`usage`（自动补 `total`）、`status`/`error` |
| `finish(...)` | 一行 `session_end`：总耗时、总 Token、轮次、步数、状态；在 `Flow.run` 的 `finally` 里保证写出 |
| `parse_session(path) -> SessionDetail` | 按节点聚合 `calls` / 耗时 / Token / `errors` / 用过的模型与档位，给出最耗时与最耗 Token 节点 |
| `list_sessions(dir, limit)` | 新文件优先的 `SessionSummary` 列表；损坏文件跳过不抛 |

安全红线：所有落盘字段经过 `sanitize`，`apiKey` / 授权头等凭据字段一律剥除，
`effectiveConfig` 只含 `providerId` / `model` / `thinkingLevel`。

## 编排层（src/pi2py/flow.py）

`PiDeps` 新增（全部可选，向后兼容）：

| 字段 | 说明 |
| --- | --- |
| `model` / `provider` / `thinking_level` | flow 级默认（provider 为 models.json 结构的完整 dict） |
| `node_configs` | 节点级配置 `{"Review": NodeConfig(...)}`，未设字段回落到 flow 级 |
| `session_dir` | 设置后自动记 JSONL Session |
| `on_step` | 每写一条 step 记录后回调（dict 参数），用于接监控管道 |

`ask()` 返回的 `RunOutput` 新增 `elapsed_ms`（该步耗时）与 `session_path`（当前会话文件）。
`Flow.run` 在结束时 `finally` 里写 `session_end` 并关闭自建的 sidecar；`Ctrl+C` /
节点异常时 `status=error`，已写入的历史行不受影响。

## Skills 层（src/pi2py/skills.py）

| 名字 | 作用 |
| --- | --- |
| `load_skills(paths)` | pi 规则的发现：`SKILL.md` 根目录 / 散 `.md` / 递归找子目录 `SKILL.md`；无 `description` 跳过、重名保留先到、路径去重 |
| `default_skill_dirs()` | 标准位置（`~/.pi/agent/skills`、`~/.agents/skills`、cwd 下同名），存在才返回 |
| `Skill` | 不可变 dataclass：name / description / file_path / base_dir / disable_model_invocation，`payload()` 转 camelCase 发给 sidecar |
| `load_skill(path)` | 读正文（剥 frontmatter）——`run_skill()` 强制注入路径用 |

`Agent(skills=[...], include_default_skills=True)` 把元数据随 `agent.run` 发给 sidecar；
`<available_skills>` 提示块与 `read_skill` 工具在 Node 侧拼装，见 [Skills](skills.md)。

## CLI（src/pi2py/cli.py，stdlib argparse + rich）

```bash
pi2py run module:flow [--config pi2py.toml] [--session-dir d] [--quiet]
pi2py sessions [--dir logs/sessions] [--limit 20]
pi2py inspect <session_id_or_path.jsonl> [--full | --step N] [--json]
```

- `run`：`module:Flow` 导入或脚本路径执行；`--config` 读 `pi2py.toml` 合并节点配置。
- `sessions`：Rich 表格——Session ID、流程、状态、轮次/步数、总耗时、总 Token、瓶颈节点。
- `inspect`：Panel（总量与覆盖记录）+ 按节点占比条表 + 步骤树；`--step N` / `--full`
  展开每步 `instructions` / `prompt` / `output`，`--json` 逐行输出原始记录。

## 运行态渲染（src/pi2py/render_flow.py）

- `summary_line(step)`：每步一行 `✓ Plan (r1) [model · high] 0.41s 244 tok (64→180) → Code`，
  `Flow.run` 在终端 + verbose 时自动打印，也可拿 `on_step` 记录自行渲染。
- `FlowRunSummary(detail).render()`：结束时紧凑汇总表（总耗时、总 Token、按节点
  `████░░` 占比条）；`inspect` 与 `print_flow_summary(detail, console)` 共用。
