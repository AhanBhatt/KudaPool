#!/usr/bin/env bash
set -euo pipefail
unset PYTHONPATH PYTHONHOME
cd "$(dirname "$0")/../.."
build=${KUDAPOOL_BUILD:-$HOME/kudapool-build}
[[ $build = /* ]] || { echo 'KUDAPOOL_BUILD must be absolute' >&2; exit 2; }
export KUDAPOOL_BUILD="$build"
export PYTHON="$build/venvs/runtime/bin/python"
if [[ ! -x "$PYTHON" ]]; then
    bash kudapool/scripts/setup-runtime.sh
fi

target=${1:-all}
case "$target" in sim|cuda-host|all) ;; *) echo 'Use sim, cuda-host or all' >&2; exit 2 ;; esac
cc -std=c99 -Wall -Wextra -Werror -O2 -I PyTorch/include -I PyTorch/libs/torch/src \
    PyTorch/tests/test_device_memory_faults.c PyTorch/libs/torch/src/device_memory.c \
    -Wl,--wrap=malloc,--wrap=calloc,--wrap=free -o "$build/arena_faults"
"$build/arena_faults"
for backend in sim cuda-host; do
    [[ $target == all || $target == "$backend" ]] || continue
    bash vLLM/scripts/build_host_modules.sh "$backend"
    dir="$build/$backend"
    # Link the same C ABI exported by the CPython extension. The embedded
    # libpython satisfies symbols used by the extension's Python entry points.
    cc -std=c99 -Wall -Wextra -Werror -O2 -I PyTorch/include -I PyTorch/libs/torch/src \
        PyTorch/tests/test_device_memory.c -L"$dir" -Wl,-rpath,"$dir" \
        -l:_torch.so $(python3.12-config --embed --ldflags) -o "$dir/arena_test"
    "$dir/arena_test" "$backend"
done
