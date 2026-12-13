#!/usr/bin/env bash
set -euo pipefail
unset PYTHONPATH PYTHONHOME
cd "$(dirname "$0")/../.."
venv="${KUDAPOOL_BUILD:-$HOME/kudapool-build}/venvs/assets"
python3.12 -m venv "$venv"
"$venv/bin/python" -m pip install --disable-pip-version-check -r kudapool/requirements/assets.lock.txt
"$venv/bin/python" -m pip check
