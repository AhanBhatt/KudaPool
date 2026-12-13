# Reproduce and review KudaPool

Run these commands from the repository root in Ubuntu 24.04 on WSL2. The
[README](../README.md) covers prerequisites, checkpoint verification, workload
preparation, the CPU reference and serving. The model weights and source prompt
text are fetched separately under [the asset lock](../assets.lock.json).

## Verify a clean checkout

```bash
git clone --branch v1.0 https://github.com/AhanBhatt/KudaPool.git kudapool-v1
cd kudapool-v1
export KUDAPOOL_BUILD="$HOME/kudapool-build/repro-v1"
export PATH="/usr/local/cuda/bin:$PATH"
bash kudapool/scripts/setup-serving.sh
export PYTHON="$KUDAPOOL_BUILD/venvs/runtime/bin/python"
for backend in sim cuda-host; do
  bash vLLM/scripts/build_host_modules.sh "$backend"
  "$PYTHON" -m kudapool check --backend "$backend" --suite tiny --output "$KUDAPOOL_BUILD/checks"
done
```

The SIM command is also suitable for a CPU-only machine. The CUDA command
verifies the device name, SM version, driver linkage and module identity. Device
time in benchmark rows is the sum of completed CUDA event intervals around
kernel launches. Host and request time use a monotonic clock. Setup and warm-up
precede the measured generation phase. Completion and generated token throughput
divide the counts by elapsed wall time of that phase, including waits and
request logging. Natural prompt latency includes queueing from scheduled arrival
and excludes tokenization. The fixed offered load can keep resident throughput
near eager throughput even when residents receive their first tokens earlier.

## Run native failure and correctness checks

```bash
mkdir -p "$KUDAPOOL_BUILD/checks"
for tool in memcheck initcheck; do
  options=()
  if [[ "$tool" == memcheck ]]; then options+=(--leak-check full); fi
  compute-sanitizer --tool "$tool" "${options[@]}" --error-exitcode 1 \
    "$PYTHON" -m kudapool check --backend cuda-host --suite tiny \
    > "$KUDAPOOL_BUILD/checks/tiny-$tool.txt" 2>&1
done
bash kudapool/scripts/check-arena.sh
bash kudapool/scripts/check-operators.sh
"$PYTHON" -m kudapool check --backend cuda-host --suite qwen
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 \
  "$PYTHON" -m kudapool check --backend cuda-host --suite qwen --limit 1 --steps 1 \
  --output "$KUDAPOOL_BUILD/checks/qwen-memcheck"
"$PYTHON" -m kudapool.verify_release --suite budgets --output "$KUDAPOOL_BUILD/checks"
"$PYTHON" -m kudapool.verify_release --suite fixed-logits --output "$KUDAPOOL_BUILD/checks"
"$PYTHON" -m kudapool.verify_release --suite upstream-policy --output "$KUDAPOOL_BUILD/checks"
```

`check-operators.sh` runs memcheck, initcheck, racecheck and synccheck on the
native kernel suite. The original-policy run exercises the original hybrid
operator composition with the new CUDA adapter. Use the eager and resident
modes of the shared graph for transfer attribution. [Compute Sanitizer manual](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)

The model budget check requires 512 MiB of device-wide free memory beyond the
selected arena size after driver and module warm-up. The live ledger tracks
KudaPool's reservation and suballocations. Whole-device observations also
reflect CUDA context storage, driver modules, the compositor and other users.

On the RTX 5070, the model rejected 2,048 MiB before starting inference.
The 3,072 and 4,096 MiB arenas both completed the probe with token IDs
`[90, 39572]` and recovered the reservation on teardown. Across the six
fixed-schedule eager/resident vectors, all 911,616 logits were identical.
[Arena budget evidence](results/release-checks/budgets.json) · [Logit comparison](results/release-checks/fixed-logits.json)

The original vLLM operator policy with the CUDA adapter completed the two
measured 8-token requests in 20.07 and 20.29 seconds, with 11,296 CUDA
launches per request. These requests had 33 and 42 input tokens and used the
original hybrid CPU/device operator composition. The locked residency
comparison uses the shared-kernel eager and resident modes.
[Original-policy measurements](results/release-checks/upstream-policy.json)

## Reproduce the EwokOS guest

Use Arm GNU Toolchain 14.3.Rel1 for x86_64 Linux targeting `aarch64-none-elf`,
GNU Make, `qemu-system-aarch64` and `mke2fs`. The toolchain archive used for
the recorded run has SHA-256
`ebaf2d47f2e7f7b645864c5c8cf839e526daed83a2e675a3525d03f5ba3d2be9`.
Set `ARM_GNU` to the extracted directory.

```bash
export EWOKOS_ROOT="$HOME/kudapool-build/ewokos"
git clone https://github.com/MisaZhu/ewokos.git "$EWOKOS_ROOT"
git -C "$EWOKOS_ROOT" checkout --detach 5ffa3824be53c7690e6395b3bee1ef1069c65390
export PATH="$ARM_GNU/bin:$PATH"
make -C "$EWOKOS_ROOT/porting.qemu/kernel" -j8 QEMU_MEM=1024
make -C "$EWOKOS_ROOT/porting.qemu/system" -j8 basic
python3.12 -m kudapool.qemu --ewokos "$EWOKOS_ROOT" --toolchain "$ARM_GNU" \
    --output "$KUDAPOOL_BUILD/checks/qemu-tiny.txt"
```

The guest runs the compiled KUDA SIM operators and a two-layer forward with
an independent Python oracle. This run uses QEMU TCG. The native benchmark
and HTTP evidence come from the physical NVIDIA device on WSL2.

## Inspect and rebuild the report

Download the evidence archive from the [v1.0 release](https://github.com/AhanBhatt/KudaPool/releases/tag/v1.0)
along with `SHA256SUMS`. `benchmark/` holds one directory for each run plus
the locked contract, manifests, arrival traces and run index. `profiles/`
holds app events, raw `.nsys-rep` captures and SQLite exports. The standalone
report embeds exact sampled steps and request rows. The archive retains every
recorded step. [Nsight Systems user guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)

```bash
tar -xzf kudapool-v1.0-evidence.tar.gz
EVIDENCE="$PWD/kudapool-v1.0-evidence"
python3.12 -m kudapool.audit_results "$EVIDENCE/benchmark" --output replay/audit.json
python3.12 -m kudapool.results_markdown replay/audit.json replay/BENCHMARK.md
python3.12 -m kudapool.trace_audit "$EVIDENCE/profiles"
python3.12 -m kudapool report --results "$EVIDENCE/benchmark" \
  --profile-results "$EVIDENCE/profiles" --output replay/kudapool-report.html
```

Open `replay/kudapool-report.html` directly in Chrome. Budget selection opens
a captured run. The slider changes the selected step across panels. Selecting
an allocation, plot point or timeline shows its recorded fields. Run `npm ci`
in `kudapool/ui`, then `npm run check -- PATH_TO_REPORT` to exercise the
replay offline at desktop and mobile widths. To regenerate the recorded demo,
generate a report with `--demo`, run `npx playwright install ffmpeg` in
`kudapool/ui`, and run `npm run record -- PATH_TO_DEMO_REPORT PATH_TO_VIDEO.webm`.
Encode the recording with `ffmpeg -i input.webm -c:v libx264 -pix_fmt yuv420p -movflags +faststart output.mp4`.

With the complete captures, native verification outputs and MP4 available,
`bash kudapool/scripts/package-release.sh BENCHMARK PROFILES CHECKS DEMO_MP4 OUTPUT`
validates the inputs and writes the release HTML, machine summary, compressed
evidence, video and SHA-256 manifest. The packager checks that the runtime
source matches the measured revision, that native evidence identifies the
RTX 5070 CUDA backend, and that `ffprobe` reports a 60–90 second video.

## Review the upstream changes

The archive includes a seven-patch core series against EwokOS projects
`aa3f0950dbe1b706a0bb88994633d80e05d470ce`. Regenerate it with
`bash kudapool/scripts/upstream-patches.sh OUTPUT_DIRECTORY`. The exporter
applies the series to the pin in a temporary Git index and checks that the
resulting PyTorch, KUDA and vLLM trees equal the release source. The patches
are ordered by dependency.

| Patches | Review surface |
| --- | --- |
| 1 | Backend boundary, synchronous native CUDA adapter and KUDA adapter |
| 2 | Bounded arena, range checks, ledger and allocator fault tests |
| 3–4 | Tensor size checks, shared coherence, alias lifetimes and C tests |
| 5 | FP32 resident operators and the shared CUDA/SIM numerical suite |
| 6 | Decoder integration, paged KV and server worker ownership |
| 7 | Guest fixture verification and allocation evidence hooks |
