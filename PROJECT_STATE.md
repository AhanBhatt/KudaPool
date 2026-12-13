# KudaPool project state

The acceptance contract is the December 12, 2026 build specification (SHA-256 `4ae55f4c15cd91fa9d36702abb607d8fd7544bb1c4bd241d9ee8cd7850269f11`). Work in the `kudapool` branch of [AhanBhatt/KudaPool](https://github.com/AhanBhatt/KudaPool). The Windows checkout is `D:\Projects\KudaPool`, available at `/mnt/d/Projects/KudaPool` in Ubuntu WSL2.

## Milestone 0 · Verified December 13, 2026

- [upstream-baseline](https://github.com/AhanBhatt/KudaPool/tree/upstream-baseline) points to [MisaZhu/ewokos.projects aa3f0950dbe1b706a0bb88994633d80e05d470ce](https://github.com/MisaZhu/ewokos.projects/commit/aa3f0950dbe1b706a0bb88994633d80e05d470ce). All 426 commits through the pin and the original Apache 2.0 [LICENSE](LICENSE) are preserved. The remote `upstream` tracks that project.
- [Original host test evidence](kudapool/BASELINE.md) comes from a fresh archive of the pin. Three strict C99 builds failed on missing POSIX clock declarations. Through the upstream `CC` override, `-D_POSIX_C_SOURCE=200809L` enabled 83 C checks, 23 Python tests, 59 vLLM tests and 13 protocol checks, all passing. All 26 fixture payload hashes matched. Two compiler warnings and a disconnect traceback remain in the logs.
- [Asset lock](assets.lock.json) covers nine Qwen files and the Dolly JSONL. The checkpoint SHA-256 is `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`. Dolly matched `2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec`. Offline rehashing and all five asset verification tests passed. No weights or prompt text are redistributed.
- Keep assets under `~/kudapool-data` and builds and isolated environments under `~/kudapool-build`. [Reproduction commands](README.md#reproduce-the-baseline) run from the checkout root. Baseline results are CPU and KUDA simulator evidence only.
- The runtime, asset and reference environments are separate. The reference setup reproduced all 40 locked packages in a second environment. It loaded official PyTorch 2.15.0+cpu and Transformers 5.27.1 even with the custom package on the parent Python path.

## Milestone 1 · Verified December 13, 2026

- The [host builder](vLLM/scripts/build_host_modules.sh) produces independent SIM and CUDA host extensions. The CUDA target links the WSL Windows driver through `libcuda.so.1`, compiles the shared operator module for `sm_120` and uses one private context with its default stream. Device operations, module lifetime and event timing stay on the owner thread. The KUDA target retains its own adapter. Every launch is synchronous.
- The NVIDIA GeForce RTX 5070 Laptop GPU reported compute capability 12.0, driver 610.74, 8,151 MiB and CUDA 13.3. The [smoke check](kudapool/backend.py) verified both aligned and odd-sized FP32 vectors, zero-fill, H2D, D2D, D2H and a real framework launch. Both targets produced 131,073 exact FP32 matches each. The negative tests rejected a hidden GPU, substituted simulator, missing build, invalid input and non-owner thread calls.
- Both extensions passed the 23 Python torch and 59 tiny vLLM compatibility tests. All 83 C checks passed in KUDA SIM. Native probe memcheck and initcheck reported zero errors. These tests cover the original hybrid policy and the backend interface.
- A fresh clone of [b12efd35](https://github.com/AhanBhatt/KudaPool/commit/b12efd35ae3f54310766b10052ad70b3df002cee) reproduced the [CUDA](kudapool/results/backend/cuda-host.json) and [SIM](kudapool/results/backend/sim.json) results with matching hashes. [Memcheck](kudapool/results/backend/memcheck.txt) reported zero leaked bytes. See the [command transcript](kudapool/results/backend/verification.txt) and [reproduction steps](README.md#verify-the-native-backend). New evidence under `kudapool/results/backend` refers to that executable source commit.

## Milestone 2 · Verified December 13, 2026

- The [device arena](PyTorch/libs/torch/src/device_memory.c) reserves one driver allocation with a post-warmup headroom check, first-fit splitting, 256-byte alignment and coalescing. It validates allocation IDs and copy ranges before use. The ledger accounts for payload categories, padding, rejected allocations, copy bytes and calls, and logical KV usage. D2D traffic belongs to the destination category.
- CUDA and KUDA SIM each reserved and released the default 4,096 MiB arena. Both passed alignment, fragmentation, reconciliation, copy and release tests. CUDA's whole-device free memory was 7,336,886,272 bytes after warmup, fell by 4,294,967,296 bytes on reservation and returned to the initial value after release in this run. The [arena transcript](kudapool/results/arena/verification.txt) records both sets of measurements and the commands.
- Deterministic failure tests covered both driver allocations during open, both host metadata allocations, a failed warmup launch and a failed allocation split. Compute Sanitizer memcheck reported zero errors and zero leaked bytes on the native arena suite. All 83 original PyTorch C checks passed on the updated simulator.

## Milestone 3 · Verified December 13, 2026

The tensor shape and view constructors now check dimension products, byte counts, storage bounds and positive slice arithmetic. Both host builds passed the five new regression cases and reran the existing compatibility, lifecycle and backend smoke suites.

Tensor views now share allocation IDs and host/device validity. Both backends passed alias tests for base release, device writes, explicit downloads, host invalidation, strided D2D clones, overlapping copies, immutable Python buffers and 10,000 consecutive allocate/view/write/free cycles. The native storage suite passed memcheck and initcheck, with zero leaked bytes. Legacy KUDA dispatch refuses arena-mode operations until they have a resident implementation. [Storage verification](kudapool/results/storage/verification.txt)

## Workloads and reference

The locked tooling environment prepared 128 development and 512 reporting prompts with the pinned Qwen tokenizer. Two runs produced byte-identical manifests and token arrays, and the verification checked disjointness, ordering, partition, token range and hashes. The local files are in `~/kudapool-data/workloads`. [Workload verification](kudapool/results/workload/verification.json)

The CPU FP32 oracle verified the tied input/output embeddings and 1,976,131,072 unique parameter bytes. It recorded 512 finite logit vectors from the fixed 32 prompts. An independent binary read verified each greedy token, margin, vector offset and the file hash. The local replay files are in `~/kudapool-data/reference`. [Reference verification](kudapool/results/reference/verification.json)

## Milestone 4 · Kernel ABI verified December 13, 2026

The CUDA/SIM module includes FP32 embedding gather, canonical-weight projection, RMSNorm, both RoPE styles, KV scatter, causal grouped-query paged attention, SwiGLU and deterministic greedy selection. The tests independently checked 2,336 FP32 outputs per backend, including page crossings and a query at position 2,047. Native memcheck, initcheck, racecheck and synccheck passed. [Operator verification](kudapool/results/operators/verification.txt)

## Memory plan

The Qwen memory planner verified 290 unique FP32 parameter allocations and a 2,731,105,792-byte planned reservation, including aligned weights and the specified KV, workspace and metadata capacities. The 2,048 MiB plan rejected the model. The 3,072 and 4,096 MiB plans fitted the static layout. The 12, 48 and 192 MiB KV options compute 32, 128 and 512 full pages. Use the reported workspace and metadata ranges in the resident graph and validate them against live allocations. [Plan output](kudapool/results/plan)

## Milestones 5 and 6 · Verified December 13, 2026

- Tiny fixture prefill and forced decode passed the independent Python oracle on native CUDA and KUDA SIM for both RoPE layouts. Eager and resident logits matched the prescribed tolerance, and the expected weight and KV copy byte counts matched. Admission, strict sampling and queued and active cancellation also passed on the tiny engine. [Tiny verification](kudapool/results/tiny/verification.txt)
- The pinned Qwen decoder ran all 24 layers on the RTX 5070. All 512 head outputs agreed with the official CPU reference on top token. Maximum relative L2 error was 0.000007047 and maximum absolute error was 0.000105143. The live arena contained 293 suballocations totaling 2,731,105,792 aligned bytes inside its one 4,096 MiB driver allocation.
- The measured resident prefill with normal device greedy sampling uploaded 2,564 bytes of metadata, downloaded one 4-byte token and reported zero weight, KV and workspace copies. The diagnostic logit run intentionally downloaded logits and checked resident H2D counters. [Qwen verification](kudapool/results/qwen/qwen_correctness.json)

## Serving, pressure and profiling verified December 13, 2026

The resident HTTP worker passed four concurrent streams, exact agreement with the official tokenizer and CPU-generated text, EOS, invalid controls, active disconnect and queue overflow. The live overload run reached four active and 64 waiting requests, returned HTTP 429 for the next request and reclaimed every page. The original 13 protocol checks passed. [HTTP verification](kudapool/results/http/http_smoke.json)

The 12 MiB KV run forced 16 preemptions and 4,096 recomputed tokens both with and without cancellation. Each non-cancelled output matched the roomy GPU reference exactly. All eight cancellations per pressure run stopped after eight emitted tokens. The 48 and 192 MiB runs recorded zero preemptions. [Pressure results](kudapool/results/pressure)

EwokOS AArch64 virt booted under QEMU and passed the 2,336 operator checks plus the two-layer fixture's prefill and three decode steps against the independent oracle. [Guest serial output](kudapool/results/qemu/serial.txt)

Nsight measured 16,105,603,588 bytes H2D and 236,383,296 bytes D2H for the eager trace. The matching resident range contained only 9,872 bytes H2D of metadata and 64 bytes D2H of token IDs. Neither trace allocated driver buffers during generation. The app counters reconciled with Nsight. The real-model minimum prompt also passed Compute Sanitizer memcheck with zero errors and leaks. [Profiler reconciliation](kudapool/results/profiler/nsight_summary.json) · [Model memcheck](kudapool/results/qwen/memcheck.txt)

The tiny verification CLI passed 15 tests in KUDA SIM, including shared-prefix COW and a sweep over every tiny model initialization allocation. Each injected failure closed the arena and allowed an empty restart. The original NPZ fixture was restored byte-for-byte after validating that all 21 arrays were identical to the version at the pin.

## v1.0 published and verified

[KudaPool v1.0](https://github.com/AhanBhatt/KudaPool/releases/tag/v1.0) is public. The annotated tag resolves to `cbb48d54379b64ee372385cd33a28b16f4648144`. All five files were downloaded from their public URLs and verified against their SHA-256 digests. The published tag rebuilt both backends, passed 15 tiny tests on each, audited all 25 runs from the downloaded bundle, and regenerated the published HTML and machine summary byte-for-byte. The v1 acceptance checklist is complete. [Asset receipt](kudapool/results/release-checks/published-assets.json) · [Published-tag reproduction](kudapool/results/release-checks/published-tag-repro.txt)

- The full audit passed on all 25 rows in `~/kudapool-build/release-benchmark`, from executable source `bfc176a219defe4cb59a51e213195304fb5d9976`. The twelve shape runs covered 96 exact paired outputs. Eager recalibration completed 64 prompts at 0.4663 requests/s and froze the arrival rate at 0.3264 requests/s with a 120-second timeout. All six natural replays completed all 512 requests with identical generated IDs for all 1,536 pairs and zero rejections or timeouts. Median run-level p95 TTFT was 10.998 s eager and 0.212 s resident. Resident generation made zero host–device copies of weights, KV or workspace. Both 12 MiB pressure runs recorded 16 preemptions and 4,096 recomputed tokens. All pressure runs matched the roomy continuation reference, including cancelled prefixes. [Measured results](kudapool/results/BENCHMARK.md)
- The standalone trace replay passed offline Chrome interaction and narrow-screen checks. The demo capture includes matched Nsight steps, page pressure, cancellation and a link to the raw release evidence. The H.264 recording in `D:\Projects\KudaPool\kudapool-build\kudapool-demo.mp4` is 79.24 seconds at 1360 × 900. The raw preliminary pressure and profiler artifacts remain in `~/kudapool-build/pressure-check` and `~/kudapool-build/nsight-final`.
- The upstream exporter verified that seven focused patches apply to the original pin and recreate the release's PyTorch, KUDA and vLLM trees. Completed standalone replay and audit tools are on the public branch. [Reproduction guide](kudapool/RELEASE.md)
- The Nsight audit now verifies all 3,112 launches and their geometries in order, exact outputs, copy call counts, and the tracked setup allocations. GitHub's SIM arena and fixture workflow passed. [CI run](https://github.com/AhanBhatt/KudaPool/actions/runs/49126809724)
- All native release checks passed. The RTX 5070 ran 15 tiny tests and produced zero sanitizer errors and zero leaked bytes. The model rejected 2,048 MiB before execution and emitted identical probe tokens at 3,072 and 4,096 MiB. All 911,616 logits in the six fixed-schedule eager/resident vectors matched exactly. The original-policy baseline ran separately and recorded real CUDA launches. [Native evidence](kudapool/results/release-checks)
- Chrome rendered the complete report offline and passed desktop and narrow-screen checks. The inspected 79.48-second H.264 recording shows the eager and resident traces, the pressure and cancellation records, and the release evidence link. A fresh public GitHub clone at `7ad0321568012e11427c5d57b14fabb578467999` rebuilt both SIM and CUDA and passed 15 tiny tests on each. It regenerated the offline report byte-for-byte, with SHA-256 `8e09794918abea5c8a470e89507034624cae59801d3d4d05d8dbec042eb1a7a4`. The verified release files are also available locally in `kudapool-build/v1.0`. [Clean SIM and report log](kudapool/results/release-checks/clean-rebuild.txt) · [Clean CUDA build log](kudapool/results/release-checks/clean-native.txt)
