#!/usr/bin/env bash
# Keep the official CPU oracle separate from the EwokOS package named torch.
set -euo pipefail
unset PYTHONPATH PYTHONHOME
root=$(cd "$(dirname "$0")/../.." && pwd)
lock="$root/kudapool/requirements/reference.lock.txt"
venv=${KUDAPOOL_BUILD:-$HOME/kudapool-build}/venvs/reference
python3.12 -I -m venv "$venv"
python="$venv/bin/python"

# Restrict the PyTorch wheel index to torch itself. Resolve its dependencies
# together with Transformers using the same frozen list.
torch_pin=$(grep '^torch==.*+cpu$' "$lock")
"$python" -Im pip install --disable-pip-version-check --no-deps \
    --index-url https://download.pytorch.org/whl/cpu "$torch_pin"
"$python" -Im pip install --disable-pip-version-check -r "$lock"
"$python" -Im pip check
HF_HUB_OFFLINE=1 "$python" -I - <<'PY'
import sys
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, Qwen2ForCausalLM

for module in (torch, transformers):
    origin = Path(module.__file__).resolve()
    if not origin.is_relative_to(Path(sys.prefix).resolve()):
        raise SystemExit(f"Unexpected {module.__name__} import from {origin}")
    print(module.__name__, module.__version__, origin)
if torch.version.cuda is not None or not torch.__version__.endswith("+cpu"):
    raise SystemExit("The reference environment requires CPU-only PyTorch")
print(Qwen2ForCausalLM.__module__, AutoTokenizer.__module__)
PY
