#!/bin/sh
# Host selftest for the torch subset C core through the libkuda CPU sim
# backend (same single-source -DKUDA_SIM idiom as projects/llm).
set -e
cd "$(dirname "$0")/.."
ROOT=$(pwd)
PROJS=$(dirname "$ROOT")
KUDA="$PROJS/kuda"
CC=${CC:-cc}

$CC -x c -std=c99 -Wall -Wextra -O2 -DKUDA_SIM -D_POSIX_C_SOURCE=200809L -pthread \
   -Iinclude -Ilibs/torch/src \
   -I"$KUDA/libs/kuda/include" -I"$KUDA/libs/kuda/src" -I"$KUDA/libs/kuda/ops" \
   libs/torch/src/tensor.c libs/torch/src/cpu_ops.c \
   libs/torch/src/kuda_dev.c libs/torch/src/device_kuda.c libs/torch/src/dispatch.c \
   libs/torch/src/quant.c libs/torch/src/device_memory.c libs/torch/src/tensor_storage.c \
   "$KUDA"/libs/kuda/src/*.c \
   "$KUDA"/libs/kuda/ops/*.cu \
   "$KUDA"/libs/kuda/ops/sim_kernels.c "$KUDA"/libs/kuda/ops/sim_perf.c \
   tests/test_torch.c \
   -lm -o "${TORCH_TEST_BIN:-tests/torch_selftest.bin}"

"${TORCH_TEST_BIN:-tests/torch_selftest.bin}"
