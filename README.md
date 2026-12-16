# pi2py

从 Python 同步调用 pi 的 agent 运行时（[@earendil-works/pi-agent-core](https://www.npmjs.com/package/@earendil-works/pi-agent-core)）：Python 侧发起请求，由打包在 wheel 里的 Node sidecar 进程代理到 pi 核心，JSONL 协议通信。另有 asyncio 传输（`pi2py.async_transport`）与异步门面（`pi2py.async_agent`）。

- `Agent`：agno 风格的门面，支持任意 `models.json` provider、流式事件、rich 渲染、审计日志
- `pi2py.harness`：用 pydantic-graph 2.x 把 AI 节点和函数节点编成一张图，执行记录与产物写入 SQLite，支持从指定节点重跑，`h.serve()` 打开实时图视图（[docs/harness.md](docs/harness.md)）

## 三条命令

```bash
uv sync                 # 安装（按 uv.lock 重建 .venv，含 dev 组）
uv run python -c "..."  # 库用法见 docs/
uv run pytest -q        # 测试
```

其他：

```bash
uv run --group docs mkdocs serve   # 本地文档（mkdocs.yml）
uv run ty check         # 类型检查
uv run ruff check .     # lint（配置见 pyproject.toml [tool.ruff]）
```

文档站：[docs/index.md](docs/index.md) 起步；Agent 用法、MCP 工具、Skills、Harness、Sidecar 机制各一页，见 `docs/`。
