# pi2py

从 Python 同步调用 pi 的 agent 运行时（[@earendil-works/pi-agent-core](https://www.npmjs.com/package/@earendil-works/pi-agent-core)）：Python 侧发起请求，由打包在 wheel 里的 Node sidecar 进程代理到 pi 核心，JSONL 协议通信。另有 asyncio 传输（`pi2py.async_transport`）与异步门面（`pi2py.async_agent`）。

- `Agent`：agno 风格的面门，支持任意 `models.json` provider、流式事件、rich 渲染、审计日志
- `Flow`：基于 pydantic-graph 的多节点流程编排（`uv sync --extra flow`）
- `pi2py` CLI：`run` 跑流程、`sessions` 列记录、`inspect` 查会话

## 三条命令

```bash
uv sync                 # 安装（按 uv.lock 重建 .venv，含 dev 组）
uv run pi2py --help     # 运行（CLI；库用法见 docs/framework-api.md）
uv run pytest -q        # 测试
```

其他：

```bash
uv run mkdocs serve     # 本地文档（mkdocs.yml）
uv run ty check         # 类型检查
uv run ruff check .     # lint（配置见 pyproject.toml [tool.ruff]）
```

文档站：[docs/index.md](docs/index.md) 起步，Sidecar 机制 / MCP 工具 / 流程编排 / 框架 API 速查见 `docs/`。
