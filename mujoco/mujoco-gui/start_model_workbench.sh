#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${MUJOCO_GUI_PYTHON:-${HIMLOCO_EDITOR_PYTHON:-python}}"
if ! command -v -- "${PYTHON_BIN}" >/dev/null 2>&1; then
    echo "错误：找不到 Python：${PYTHON_BIN}" >&2
    exit 1
fi
if ! "${PYTHON_BIN}" -c 'import mujoco, numpy, PIL' 2>/dev/null; then
    echo "错误：当前 Python 缺少 mujoco、numpy 或 Pillow。" >&2
    exit 1
fi
export PYTHONPATH="${SCRIPT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec "${PYTHON_BIN}" -m runtime_control.model_workbench "$@"
