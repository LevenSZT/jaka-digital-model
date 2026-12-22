#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "$0")"
export PYTHONUTF8=1
if [ ! -x .venv/bin/python ]; then
  echo "Create .venv and install requirements-dev.txt first; see docs/01_环境安装.md"
  exit 1
fi
exec .venv/bin/python scripts/desktop_twin.py "$@"
