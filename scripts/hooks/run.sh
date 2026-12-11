#!/usr/bin/env bash
# pre-commit 用 language: system 时，钩子只拿到 git 进程的 PATH。
# 从 GUI 客户端 / IDE 提交时 PATH 里往往没有 ~/.local/bin、~/.cargo/bin，
# 于是 uv / ruff 找不到。把这个脚本放进仓库（如 scripts/hooks/run.sh）并在钩子
# entry 前加一层：entry: scripts/hooks/run.sh uv run ruff check --force-exclude
set -euo pipefail
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:/usr/local/bin:$PATH"
exec "$@"
