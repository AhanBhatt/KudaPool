#!/usr/bin/env bash
set -euo pipefail
unset PYTHONPATH PYTHONHOME
export LC_ALL=C.UTF-8
cd "$(dirname "$0")/../.."
export KUDAPOOL_BUILD=${KUDAPOOL_BUILD:-$HOME/kudapool-build}
[[ $KUDAPOOL_BUILD = /* ]] || { echo "KUDAPOOL_BUILD must be absolute" >&2; exit 2; }
export PYTHON="$KUDAPOOL_BUILD/venvs/runtime/bin/python"
export PATH="${CUDA_HOME:-/usr/local/cuda}/bin:$PATH"
if [[ ! -x "$PYTHON" ]]; then
    bash kudapool/scripts/setup-runtime.sh
fi
run=$(mktemp -d "$KUDAPOOL_BUILD/operators.XXXXXXXX")
echo "Operator evidence in $run"
cp -R vLLM/tests vLLM/scripts "$run/"
exec > >(tee "$run/verification.txt") 2>&1
set -x
git rev-parse HEAD
nvcc --version
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv
compute-sanitizer --version
for backend in sim cuda-host; do
    bash vLLM/scripts/build_host_modules.sh "$backend"
    dir="$KUDAPOOL_BUILD/$backend"
    "$PYTHON" -m kudapool doctor --backend "$backend" > "$run/$backend-doctor.json"
    cc -std=c99 -O2 -Wall -Wextra -Werror -I PyTorch/include -I PyTorch/libs/torch/src \
        PyTorch/tests/test_resident_ops.c -L"$dir" -Wl,-rpath,"$dir" \
        -l:_torch.so $(python3.12-config --embed --ldflags) -lm -o "$dir/operator_test"
    "$dir/operator_test" "$backend"
    TEST_BACKEND="$backend" PYTHONPATH="$dir:$PWD/PyTorch:$PWD/vLLM:$run/tests" \
        "$PYTHON" -m unittest -v kudapool.tests.test_resident_model
done
for tool in memcheck initcheck racecheck synccheck; do
    compute-sanitizer --tool "$tool" --error-exitcode 1 \
        "$KUDAPOOL_BUILD/cuda-host/operator_test" cuda-host > "$run/$tool.txt" 2>&1
    tail -3 "$run/$tool.txt"
done
set +x
echo "Both resident operator ABI suites passed."
