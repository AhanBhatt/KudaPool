#!/bin/sh
# Run with sim or cuda-host. Existing selftests source this from vLLM and
# pass their own positional arguments, so select via HOST_BACKEND when sourced.
case "${0##*/}" in
    build_host_modules.sh)
        set -e
        cd "$(dirname "$0")/.."
        HOST_BACKEND=${1:-sim}
        ;;
esac
ROOT=$(pwd)
PROJS=$(dirname "$ROOT")
KUDA="$PROJS/kuda"
PT="$PROJS/PyTorch"
LLM="$PROJS/llm"
CC=${CC:-cc}
PY=${PYTHON:-$(command -v python3.12 || command -v python3)}
PYINC=$("$PY" -c "import sysconfig; print(sysconfig.get_paths()['include'])")
HOST_BACKEND=${HOST_BACKEND:-sim}
BUILD="${KUDAPOOL_BUILD:-$HOME/kudapool-build}/$HOST_BACKEND"
SOURCE_REV=$(git -C "$PROJS" rev-parse HEAD 2>/dev/null || echo unknown)

case "$(uname)" in
Darwin) SHARED="-shared -undefined dynamic_lookup" ;;
*)      SHARED="-shared" ;;
esac

# Keep the vendor headers, sources and driver linkage mutually exclusive.
build_torch() {
    $CC -x c -std=c99 -Wall -O2 -D_POSIX_C_SOURCE=200809L -DTORCH_HOST_BUILD \
        "-DTORCH_SOURCE_REV=\"$SOURCE_REV\"" -pthread -fPIC $SHARED \
        -I"$PT/include" -I"$PT/libs/torch/src" -I"$PYINC" \
        "$PT/module/torchmodule.c" "$PT/module/host_device.c" "$PT/module/host_resident.c" \
        "$PT/libs/torch/src/tensor.c" "$PT/libs/torch/src/cpu_ops.c" \
        "$PT/libs/torch/src/kuda_dev.c" "$PT/libs/torch/src/dispatch.c" \
        "$PT/libs/torch/src/quant.c" "$PT/libs/torch/src/device_memory.c" \
        "$PT/libs/torch/src/tensor_storage.c" \
        "$@" -lm -o "$BUILD/_torch.so"
}

build_modules() {
    case "$BUILD" in
        /*) ;;
        *) echo "KUDAPOOL_BUILD must be an absolute path" >&2; return 2 ;;
    esac
    case "$HOST_BACKEND" in
    sim)
        mkdir -p "$BUILD" || return 1
        build_torch -DKUDA_SIM "$PT/libs/torch/src/device_kuda.c" \
            -I"$KUDA/libs/kuda/include" -I"$KUDA/libs/kuda/src" -I"$KUDA/libs/kuda/ops" \
            "$KUDA"/libs/kuda/src/*.c "$KUDA"/libs/kuda/ops/*.cu \
            "$KUDA/libs/kuda/ops/sim_kernels.c" "$KUDA/libs/kuda/ops/sim_perf.c" || return 1
        ;;
    cuda-host)
        mkdir -p "$BUILD" || return 1
        CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
        "${NVCC:-$CUDA_HOME/bin/nvcc}" -O2 -lineinfo -arch=sm_120 -cubin \
            "$KUDA/scripts/ops_all.cu" -o "$BUILD/ops.cubin" || return 1
        build_torch "$PT/libs/torch/src/device_cuda.c" -I"$CUDA_HOME/include" \
            -DTORCH_NATIVE_NVTX \
            "-DTORCH_CUDA_MODULE=\"$BUILD/ops.cubin\"" \
            -L/usr/lib/wsl/lib -l:libcuda.so.1 || return 1
        ;;
    *) echo "Expected sim or cuda-host, got $HOST_BACKEND" >&2; return 2 ;;
    esac

    $CC -x c -std=c99 -Wall -O2 -D_POSIX_C_SOURCE=200809L -fPIC $SHARED \
        -I"$LLM/include" -I"$PYINC" module/vllmmodule.c \
        "$LLM"/libs/gguf/src/*.c "$LLM"/libs/tok/src/*.c \
        -lm -o "$BUILD/_vllm.so"
}

build_modules || { rc=$?; return "$rc" 2>/dev/null || exit "$rc"; }
export PYTHONPATH="$BUILD:$PT:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
