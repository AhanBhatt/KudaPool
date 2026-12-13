#!/usr/bin/env bash
set -euo pipefail
unset PYTHONPATH PYTHONHOME
cd "$(dirname "$0")/../.."
bash kudapool/scripts/setup-runtime.sh
py="${KUDAPOOL_BUILD:-$HOME/kudapool-build}/venvs/runtime/bin/python"
"$py" -Im pip install --disable-pip-version-check -r kudapool/requirements/serving.lock.txt
"$py" -Im pip check
