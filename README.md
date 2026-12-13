# KudaPool

KudaPool explores GPU residency and memory accounting in the EwokOS PyTorch
and vLLM subsets. The separate C `libllm` engine already supports persistent
device buffers. This checkout retains the [Apache 2.0 license](LICENSE) and
history of [EwokOS projects](https://github.com/MisaZhu/ewokos.projects/tree/aa3f0950dbe1b706a0bb88994633d80e05d470ce).

The project covers [the original tests and inherited failures](kudapool/BASELINE.md),
asset verification, a native CUDA backend, a fixed device-memory arena and
shared tensor storage. Qwen2.5-0.5B-Instruct runs through the resident decoder
on the RTX 5070. The [benchmark results](kudapool/results/BENCHMARK.md) cover
the shape sweep, the three natural-prompt comparisons and all six KV pressure runs.
See the [reproduction guide](kudapool/RELEASE.md) for commands and evidence layout.

The [v1.0 release page](https://github.com/AhanBhatt/KudaPool/releases/tag/v1.0)
is the download location for the standalone report, recorded demo, raw
evidence, and focused upstream patch series.

## Supported scope

The resident path runs the pinned Qwen2.5-0.5B-Instruct checkpoint in FP32
with greedy sampling, a 2,048-token context, and one device-owning worker.
It serves up to four active requests and queues up to 64. The CUDA builds
use synchronous kernels and one fixed 4 GiB runtime-owned arena by default.
The arena cap covers the runtime's tensors and scratch space. The CUDA
context, modules, and other GPU clients contribute to whole-device usage.

Native inference and performance were tested on the RTX 5070 Laptop GPU
under Ubuntu 24.04 on WSL2. Separate host KUDA simulation and EwokOS AArch64
QEMU runs verify the decoder fixtures and portable operators on CPU.
Physical EwokOS GPU boards, quantized resident inference, training,
multi-GPU execution, asynchronous kernels, and alternate sampling policies
are outside this release's tested scope.

The pinned upstream `-std=c99` host scripts fail on GCC 13 without the POSIX
clock declarations. The baseline rerun exposes those declarations through
`-D_POSIX_C_SOURCE=200809L`. Its logs also preserve GCC warnings in the
attention and tokenizer code and an inherited broken pipe when a client
disconnects. [Original logs and fixture hashes](kudapool/BASELINE.md)

## Measured shape sweep

Each cell ran four warm-up requests and 16 measured requests with 32 generated
tokens each. The inputs are synthetic token sequences. The two modes used the
same FP32 CUDA module, engine settings, step schedule, and token outputs in
every cell.

| Input tokens | Active cap | Eager median TTFT (ms) | Resident median TTFT (ms) | Eager tokens/s | Resident tokens/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 314.07 | 47.22 | 4.83 | 48.56 |
| 128 | 4 | 343.06 | 54.57 | 16.23 | 132.76 |
| 512 | 1 | 1,327.27 | 243.55 | 3.29 | 20.62 |
| 512 | 4 | 1,517.13 | 303.50 | 11.07 | 63.18 |
| 1,536 | 1 | 4,527.22 | 1,005.41 | 2.62 | 14.45 |
| 1,536 | 4 | 7,173.43 | 1,828.26 | 5.89 | 24.65 |

The matched Nsight replay checked 3,112 kernel launches with the same names,
grid and block sizes, and dynamic shared-memory sizes in the same order.
Generation used 16,105,603,588 bytes of H2D copies and 236,383,296 bytes of D2H
copies in eager mode. Resident mode used 9,872 bytes of metadata H2D and 64
bytes of output IDs D2H. Neither mode made driver allocations in the measured
generation range. [Nsight reconciliation](kudapool/results/profiler/nsight_summary.json)

## Natural prompts at fixed offered load

Each mode replayed 512 Dolly prompts for each of three seeds at the same
offered rate of 0.3264 requests/s. Time to first token includes engine
queueing from scheduled arrival and excludes tokenization. Both modes
completed every request with no rejections or timeouts. All 1,536 paired
token sequences matched.

| Seed | Eager p95 TTFT (s) | Resident p95 TTFT (s) | Eager tokens/s | Resident tokens/s |
| ---: | ---: | ---: | ---: | ---: |
| 7 | 13.557 | 0.208 | 11.041 | 11.117 |
| 17 | 10.998 | 0.218 | 10.655 | 10.771 |
| 27 | 5.837 | 0.212 | 9.871 | 9.911 |

The median of the three run-level p95 values fell from 10.998 s to 0.212 s.
Throughput includes time spent waiting for scheduled arrivals. The resident
runs recorded zero transfers of weights, KV, or workspace during generation.

## Verify the device-memory arena

```bash
bash kudapool/scripts/check-arena.sh
```

The test reserves 4,096 MiB on each backend and then releases it. It also
uses a separate 1 KiB arena to verify exact allocation offsets, accounting
and copy ranges. Allocation faults and partial initialization failures are
covered by the injected test cases. The transcript includes the native
memcheck run and device-wide free memory before reservation, after
reservation and after release. [Arena verification](kudapool/results/arena/verification.txt)

The backend test script also exercises alias lifetimes, exact copy and
transfer counts, mutable Python buffer ownership, strided device copies and
10,000 allocation and release cycles on each backend. [Storage verification](kudapool/results/storage/verification.txt)

Native tiny-model memcheck and initcheck reported zero errors. The real
model matched all 512 top tokens against the CPU FP32 reference, with a
maximum relative L2 error of `7.05e-6` and a maximum absolute error of
`1.06e-4`. The native 3,072 and 4,096 MiB arenas completed the same probe
with identical output IDs. The 2,048 MiB plan rejected the model up front.
[Native checks](kudapool/results/release-checks) · [Real-model correctness](kudapool/results/qwen/qwen_correctness.json)

The 12 MiB KV pool forced 16 preemptions and 4,096 recomputed tokens in each
pressure run. The 48 and 192 MiB runs recorded no preemptions. In all three
cancellation runs, eight requests cancelled after eight emitted tokens.
Completed continuations and cancelled prefixes matched the uninterrupted
192 MiB reference exactly. [Pressure results](kudapool/results/BENCHMARK.md#kv-capacity-pressure)

## Verify the native backend

Use the Ubuntu 24.04 WSL2 prerequisites below, plus binutils, the Windows
NVIDIA driver exposed to WSL, CUDA Toolkit 13.3, Compute Sanitizer and
Nsight Systems. [NVIDIA's CUDA on WSL setup](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)
describes driver and toolkit installation. The native gate targets the RTX 5070 Laptop GPU at ordinal 0
with compute capability 12.0. The tested system uses `/usr/local/cuda`
and `/usr/lib/wsl/lib/libcuda.so.1`. Run from the repository root.

```bash
bash kudapool/scripts/setup-runtime.sh
bash kudapool/scripts/check-backends.sh
```

This command builds both targets, runs the checks and prints the location
of a fresh results directory. To run just one target, use the following
commands. Substitute `sim` for `cuda-host` in all three commands for CPU
simulation. The host probes need no downloaded model.

```bash
export PYTHON="$HOME/kudapool-build/venvs/runtime/bin/python"
bash vLLM/scripts/build_host_modules.sh cuda-host
"$PYTHON" -m kudapool doctor --backend cuda-host
"$PYTHON" -m kudapool check --backend cuda-host --suite backend
```

Run `"$PYTHON" -m kudapool check --backend cuda-host --suite tiny` for the
fixture forward, prefix COW, aliases and allocator rollback. The
[release verification guide](kudapool/RELEASE.md) covers native checks,
QEMU and evidence reproduction.

The [host builder](vLLM/scripts/build_host_modules.sh) places `_torch.so` and
`_vllm.so` in separate `sim/` and `cuda-host/` directories under the build root.
The native module uses the [CUDA Driver API](PyTorch/libs/torch/src/device_cuda.c)
and a fresh `sm_120` image from the shared [operator sources](kuda/scripts/ops_all.cu).
The [KUDA adapter](PyTorch/libs/torch/src/device_kuda.c) supplies the simulator
and preserves the EwokOS module-loading path. The [private interface](PyTorch/libs/torch/src/device_backend.h)
keeps vendor headers out of the framework. Rebuild after moving the build
directory because the native extension embeds its cubin path.

The [backend check](kudapool/backend.py) verifies the extension, driver
linkage, backend name, physical GPU and SM version. It checks all FP32
outputs of two timed `vec_add` launches and requires an additional completed
device launch for `torch.add`. This prevents a CPU implementation from
passing on the strength of correct values alone. CUDA and SIM run in
separate processes. The compatibility suites still exercise CPU operators.

### Recorded results

The [full verification transcript](kudapool/results/backend/verification.txt)
comes from a clean clone of [b12efd35](https://github.com/AhanBhatt/KudaPool/commit/b12efd35ae3f54310766b10052ad70b3df002cee)
on Ubuntu 24.04.3 under WSL2, NVIDIA driver 610.74 and nvcc 13.3.33.
The [CUDA run](kudapool/results/backend/cuda-host.json) and
[SIM run](kudapool/results/backend/sim.json) matched the independently computed
FP32 output bytes for every element. Their SHA-256 output hashes also matched.

| Native probe | Exact matches | Three device buffers | CUDA event interval |
| --- | ---: | ---: | ---: |
| Aligned `vec_add` | 65,536 | 786,432 bytes | 0.535328 ms |
| Odd-length `vec_add` | 65,537 | 786,444 bytes | 0.055552 ms |

These are individual smoke checks. The first launch can include lazy initialization.
No inference or speedup estimate follows from these times. The JSON copy sizes
come from the submitted buffer lengths. Each probe uploads two inputs, seeds
and clears the output, reads back the zeros, launches, copies the result
device-to-device, downloads it and frees all three buffers. The CUDA memory
snapshot describes the whole device. The buffer column counts only requested
payload bytes for that probe.

The gate rejected a hidden GPU, a missing build and SIM substituted for
CUDA. [Memcheck](kudapool/results/backend/memcheck.txt) found zero errors and
zero leaked bytes. [Initcheck](kudapool/results/backend/initcheck.txt) found
zero errors. Sanitizer coverage here is limited to the backend probes.

## Reproduce the baseline

Use Ubuntu 24.04 in WSL2, Git, GCC, Bash, Python 3.12, `python3.12-dev` and
`python3.12-venv`. Work from the repository root. The baseline script extracts
the original commit into a fresh Linux directory and uses port 8093 briefly.

```bash
bash kudapool/scripts/setup-runtime.sh
bash kudapool/scripts/baseline.sh
bash kudapool/scripts/setup-assets.sh
~/kudapool-build/venvs/assets/bin/python -m kudapool assets
python3.12 -m kudapool assets --verify
python3.12 -m unittest -v kudapool.tests.test_assets
```

The download uses the public [Qwen2.5-0.5B-Instruct checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)
(Apache 2.0) and [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k/tree/d72c16e4644a463b9c678c71d9440befd4594556)
([CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)).
[assets.lock.json](assets.lock.json) lists revisions, relative paths, sizes
and SHA-256 digests for all ten files. Downloads stay under `~/kudapool-data`.
Use `assets --verify` for an offline check or `assets --force-download` to
replace corrupted downloads. Build outputs and virtual environments stay
under `~/kudapool-build`. Override these roots with absolute Linux paths in
`KUDAPOOL_DATA` and `KUDAPOOL_BUILD`.

For later numerical comparisons, `bash kudapool/scripts/setup-reference.sh`
installs the [locked official CPU packages](kudapool/requirements/reference.lock.txt)
into a third environment. Use its Python with `-I` and clear `PYTHONPATH`
so the custom `torch` cannot shadow the reference implementation.

## Prepare the reproducible prompt workload

```bash
bash kudapool/scripts/setup-assets.sh
~/kudapool-build/venvs/assets/bin/python -m kudapool prepare
```

The command verifies the pinned tokenizer files and Dolly digest before
tokenizing. It writes a manifest and JSONL token IDs under
`~/kudapool-data/workloads`. The 128 development and 512 reporting prompts
are disjoint and sorted by the prescribed SHA-256 keys. Regenerating the
files produced identical bytes. The [verification summary](kudapool/results/workload/verification.json)
records their hashes and distributions. The JSONL uses instructions and
contexts from Databricks Dolly 15k under CC BY-SA 3.0.

To generate the CPU FP32 reference with the pinned Transformers model, run
this command from the repository root after setup and workload preparation.

```bash
env -u PYTHONPATH -u PYTHONHOME HF_HUB_OFFLINE=1 \
    "$HOME/kudapool-build/venvs/reference/bin/python" -m kudapool reference
```

The reference writes full FP32 logits and the forced continuation IDs to
`~/kudapool-data/reference`. It uses development records 64 through 95,
keeps the first 128 IDs of longer prompts and records 16 vectors per prompt
before successive greedy picks. [Verified CPU reference](kudapool/results/reference/verification.json)

## Inspect the Qwen memory plan

```bash
python3.12 -m kudapool plan --config kudapool/configs/qwen05b.json
```

The planner verifies the checkpoint digest and reconciles the tensor header
with the configured shapes. It reports unique FP32 weight bytes, aligned
workspace and metadata offsets, KV pages and the required reservation. Use
`--arena-mib` and `--kv-mib` to evaluate the specified budget variants.
Its acceptance result covers static capacity. Each live arena still needs
the backend's post-warmup headroom check. [Verified plan variants](kudapool/results/plan)

## Run Qwen inference

```bash
bash kudapool/scripts/setup-serving.sh
bash vLLM/scripts/build_host_modules.sh cuda-host
~/kudapool-build/venvs/runtime/bin/python -m kudapool serve --port 8080
```

The OpenAI-compatible server exposes `/v1/models`, `/v1/chat/completions`
and `/v1/completions`. It defaults to localhost and greedy FP32 generation.
The native engine runs on one owner thread and serves up to four active
requests with 64 waiting. The runtime handles EOS from the pinned Qwen
generation configuration and reclaims pages when clients disconnect.
Unsupported sampling and requests exceeding the context or KV pool
return explicit errors.

The [Qwen correctness run](kudapool/results/qwen/qwen_correctness.json)
compared 512 logit vectors against the locked CPU reference. The two-layer
fixture uses the independent upstream Python oracle. Run it on both backends
with `bash kudapool/scripts/check-operators.sh`. Use
`python -m kudapool.http_smoke --output DIR` in the runtime environment
to exercise the HTTP integration. [Recorded HTTP smoke results](kudapool/results/http/http_smoke.json)

## Collect the workload matrix and traces

Run the locked workload on a quiet native CUDA host after preparing the
token files. Each run writes its environment, request log, step log,
allocation snapshots and summary into its own directory.

```bash
PY="$HOME/kudapool-build/venvs/runtime/bin/python"
"$PY" -m kudapool bench --suite all --output "$HOME/kudapool-data/benchmark"
"$PY" -m kudapool.audit_results "$HOME/kudapool-data/benchmark" --output report/audit.json
```

To collect the matched Nsight traces, run this from the CUDA host after
installing Nsight Systems.

```bash
OUT="$HOME/kudapool-data/profiles"
mkdir -p "$OUT"
for mode in resident eager; do
  nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none -o "$OUT/$mode" \
    "$PY" -m kudapool profile --mode "$mode" --output "$OUT"
  nsys export --type sqlite -o "$OUT/$mode.sqlite" "$OUT/$mode.nsys-rep"
done
"$PY" -m kudapool.trace_audit "$OUT"
"$PY" -m kudapool report --results "$HOME/kudapool-data/benchmark" \
  --profile-results "$OUT" --output report/index.html
```

The trace includes setup and excluded warm-up. Its measured NVTX range has
the same workload in each mode. The trace auditor reconciles actual CUDA
copy totals with the runtime ledger by direction and checks the measured
range for added driver allocations. [Recorded trace audit](kudapool/results/profiler/nsight_summary.json)

Run the separate guest check with the pinned EwokOS AArch64 virt SDK and
root filesystem, Arm GNU AArch64 bare-metal toolchain and QEMU. The
[guest reproduction guide](kudapool/RELEASE.md#reproduce-the-ewokos-guest)
lists the SDK pin and build commands.

```bash
python3.12 -m kudapool.qemu --ewokos "$EWOKOS_ROOT" --toolchain "$ARM_GNU" \
    --output "$HOME/kudapool-build/qemu-tiny.txt"
```

## Upstream project overview

### evokes.apps
more apps for evokes

Larger standalone projects built by `make projs` (see `Makefile`'s `DIRS`).
Highlights:

- **PyTorch** (`PyTorch/`) — milestone: an inference-first, PyTorch-compatible
  `torch` subset (libtorch.a C core + dlopen'd `_torch` CPython extension +
  pure-Python `torch`/`torch.nn` package) dispatching through KUDA on the
  CPython 3.12 port; guest suite in `data/test/pytorch/`
- **vLLM** (`vLLM/`) — milestone: a vLLM-compatible serving subset on the
  torch subset + KUDA — offline `LLM`/`SamplingParams` engine with
  continuous batching, paged KV blocks (CoW, prefix caching), GGUF/HF/
  npz loading with Q4_K/Q6_K keep-quantized weights, and an
  OpenAI-compatible HTTP server (`python3 -m
  vllm.entrypoints.openai.api_server`, SSE streaming); guest suite in
  `data/test/vllm/`
- **python** (`python/3.12/`) — static CPython 3.12 port; builds the plain
  interpreter + stdlib extensions only. PyTorch/vLLM drive its explicit
  `torch-ext`/`vllm-ext` targets to install `_torch`/`_vllm` as dlopen'd
  extensions into lib-dynload (dependency direction: PyTorch/vLLM → Python)
- **kuda** (`kuda/`) — CUDA-driver-API-compatible compute layer (CPU sim +
  per-machine BSP back ends)
- **llm** (`llm/`) — on-device quantized LLM inference over KUDA
- GPU API stacks (`opengl/`, `vulkan/`, `opencl/`), `sdl2`, `imgui`, `nx11`,
  browser, `lighttpd`, `git`, emulators (`macemu`, `minivmac`, `nesemu`,
  `re3`) and games
