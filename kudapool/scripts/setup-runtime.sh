#!/usr/bin/env bash
# Keep the EwokOS torch subset isolated from the official reference packages.
set -euo pipefail
unset PYTHONHOME PYTHONPATH
root=$(cd "$(dirname "$0")/../.." && pwd)
venv=${KUDAPOOL_BUILD:-$HOME/kudapool-build}/venvs/runtime
python3.12 -m venv "$venv"
"$venv/bin/python" -Im pip install --disable-pip-version-check -r "$root/kudapool/requirements/runtime.txt"
"$venv/bin/python" -I - <<'PY'
from pathlib import Path
import sysconfig
from importlib.util import find_spec

if not (Path(sysconfig.get_path("include")) / "Python.h").is_file():
    raise SystemExit("Install the Python 3.12 development headers")
if find_spec("torch") is not None:
    raise SystemExit("Remove third-party torch from the runtime venv")
PY
