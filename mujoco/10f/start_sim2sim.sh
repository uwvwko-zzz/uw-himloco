#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/uwvwko/miniconda3/envs/gym/bin/python}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "错误：找不到 Python：$PYTHON_BIN" >&2
  echo "请先激活包含 mujoco、onnxruntime、numpy、PyYAML 的 Conda 环境。" >&2
  exit 1
fi

exec "$PYTHON_BIN" "$SCRIPT_DIR/play_sim2sim.py" "$@"
