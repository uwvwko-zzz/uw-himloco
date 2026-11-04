#!/usr/bin/env bash
set -euo pipefail
W1W2_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
W1W2_PYTHON="${W1W2_PYTHON:-${HOME}/miniconda3/envs/lab/bin/python}"
if [[ ! -x "$W1W2_PYTHON" ]]; then
  echo "找不到 Python：$W1W2_PYTHON，请设置 W1W2_PYTHON。" >&2
  exit 1
fi
export MUJOCO_GL="${MUJOCO_GL:-egl}"
exec "$W1W2_PYTHON" -u "$W1W2_SCRIPT_DIR/play_gui.py" "$@"
