#!/bin/sh
set -eu
cd -- "$(dirname -- "$0")"
python="${MINIGO_PYTHON:-.venv/bin/python}"
if ! "$python" -B -c 'import importlib.util,sys; sys.exit(importlib.util.find_spec("torch") is None)' >/dev/null 2>&1; then
    printf '%s\n' '请先创建 .venv 并安装 requirements.txt（见 README.md）。' >&2
    exit 1
fi
exec "$python" -B app/minigo_web.py "$@"
