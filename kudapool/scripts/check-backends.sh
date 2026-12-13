#!/usr/bin/env bash
# Build both extensions and keep the smoke evidence separate from benchmarks.
set -euo pipefail
unset PYTHONPATH PYTHONHOME
export LC_ALL=C.UTF-8 PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")/../.."
export KUDAPOOL_BUILD=${KUDAPOOL_BUILD:-$HOME/kudapool-build}
[[ $KUDAPOOL_BUILD = /* ]] || { echo "KUDAPOOL_BUILD must be absolute" >&2; exit 2; }
export PYTHON="$KUDAPOOL_BUILD/venvs/runtime/bin/python"
export PATH="${CUDA_HOME:-/usr/local/cuda}/bin:$PATH"
if [[ ! -x "$PYTHON" ]]; then
    bash kudapool/scripts/setup-runtime.sh
fi

run=$(mktemp -d "$KUDAPOOL_BUILD/check.XXXXXXXX")
out="$run/results"
mkdir "$out" "$run/vLLM"
echo "Backend evidence in $out"
# The upstream tests regenerate fixtures. Work in a private Linux directory.
cp -R vLLM/tests vLLM/scripts "$run/vLLM/"
exec > >(tee "$out/verification.txt") 2>&1
set -x
date -u +%FT%TZ
git rev-parse HEAD
git rev-parse aa3f0950dbe1b706a0bb88994633d80e05d470ce^{tree}
grep '^PRETTY_NAME=' /etc/os-release
uname -srm
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv
nvcc --version
"$PYTHON" --version
cc --version
nsys --version
compute-sanitizer --version
for backend in sim cuda-host; do
    bash vLLM/scripts/build_host_modules.sh "$backend"
    dir="$KUDAPOOL_BUILD/$backend"
    readelf -d "$dir/_torch.so" | grep NEEDED
    "$PYTHON" -m kudapool doctor --backend "$backend" > "$out/$backend-doctor.json"
    "$PYTHON" -m kudapool check --backend "$backend" --suite backend > "$out/$backend.json"
    TEST_BACKEND="$backend" "$PYTHON" -m unittest -v kudapool.tests.test_backend.AdapterLifecycle
    (
        export PYTHONPATH="$dir:$PWD/PyTorch:$PWD/vLLM"
        "$PYTHON" -m unittest discover -s data/test/pytorch
        "$PYTHON" -m unittest discover -s "$run/vLLM/tests"
    ) 2>&1 | tee "$out/$backend-compatibility.txt"
    grep -q '^Ran 23 tests in ' "$out/$backend-compatibility.txt"
    grep -q '^Ran 59 tests in ' "$out/$backend-compatibility.txt"
    [[ $(grep -cx 'OK' "$out/$backend-compatibility.txt") == 2 ]]
    PYTHONPATH="$dir:$PWD/PyTorch:$PWD/vLLM" \
        "$PYTHON" -m unittest -v kudapool.tests.test_tensor_bounds kudapool.tests.test_tensor_storage
    cc -std=c99 -Wall -Wextra -Werror -O2 -I PyTorch/include -I PyTorch/libs/torch/src \
        PyTorch/tests/test_tensor_storage.c -L"$dir" -Wl,-rpath,"$dir" \
        -l:_torch.so $(python3.12-config --embed --ldflags) -o "$dir/storage_test"
    "$dir/storage_test" "$backend"
done
TORCH_TEST_BIN="$run/torch_selftest.bin" bash PyTorch/scripts/run_host_selftest.sh
"$PYTHON" -m unittest -v kudapool.tests.test_backend.BackendGate
"$PYTHON" - "$out" <<'PY'
import json
from pathlib import Path
import sys

results = Path(sys.argv[1])
def outputs(target):
    result = json.loads((results / f"{target}.json").read_text())
    return [probe["output_sha256"] for probe in result["smoke"]["probes"]]

if outputs("sim") != outputs("cuda-host"):
    raise SystemExit("SIM and CUDA results differ")
print("Matching aligned and odd FP32 output hashes on both backends")
PY

for tool in memcheck initcheck; do
    extra=()
    if [[ $tool == memcheck ]]; then extra=(--leak-check full); fi
    compute-sanitizer --tool "$tool" "${extra[@]}" --error-exitcode 1 \
        "$PYTHON" -m kudapool check --backend cuda-host --suite backend \
        > "$out/$tool.txt" 2>&1
    grep 'ERROR SUMMARY: 0 errors' "$out/$tool.txt"
    compute-sanitizer --tool "$tool" "${extra[@]}" --error-exitcode 1 \
        "$KUDAPOOL_BUILD/cuda-host/storage_test" cuda-host \
        > "$out/storage-$tool.txt" 2>&1
    grep 'ERROR SUMMARY: 0 errors' "$out/storage-$tool.txt"
done
set +x
echo 'Both backend smoke suites passed.'
