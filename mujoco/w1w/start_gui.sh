#!/usr/bin/env bash
set -euo pipefail
W1W_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
W1W_PYTHON="${W1W_PYTHON:-${HOME}/miniconda3/envs/gym/bin/python}"
if [[ ! -x "$W1W_PYTHON" ]]; then
  echo "找不到 Python：$W1W_PYTHON，请设置 W1W_PYTHON。" >&2
  exit 1
fi
export MUJOCO_GL="${MUJOCO_GL:-egl}"
W1W_GUI_ARGS=(--gui)
for arg in "$@"; do
  case "$arg" in --headless|--gui|--g) W1W_GUI_ARGS=(); break;; esac
done
exec "$W1W_PYTHON" -u "$W1W_SCRIPT_DIR/play_gui.py" "${W1W_GUI_ARGS[@]}" "$@"
