# KudaPool project state

The requested first pass stops after milestones 0 and 1 of the December 12, 2026 build specification (SHA-256 `4ae55f4c15cd91fa9d36702abb607d8fd7544bb1c4bd241d9ee8cd7850269f11`). Work in the `kudapool` branch of [AhanBhatt/KudaPool](https://github.com/AhanBhatt/KudaPool). The Windows checkout is `D:\Projects\KudaPool`, available at `/mnt/d/Projects/KudaPool` in Ubuntu WSL2.

## Milestone 0 · Verified December 13, 2026

- [upstream-baseline](https://github.com/AhanBhatt/KudaPool/tree/upstream-baseline) points to [MisaZhu/ewokos.projects aa3f0950dbe1b706a0bb88994633d80e05d470ce](https://github.com/MisaZhu/ewokos.projects/commit/aa3f0950dbe1b706a0bb88994633d80e05d470ce). All 426 commits through the pin and the original Apache 2.0 [LICENSE](LICENSE) are preserved. The remote `upstream` tracks that project.
- [Original host test evidence](kudapool/BASELINE.md) comes from a fresh archive of the pin. Three strict C99 builds failed on missing POSIX clock declarations. Through the upstream `CC` override, `-D_POSIX_C_SOURCE=200809L` enabled 83 C checks, 23 Python tests, 59 vLLM tests and 13 protocol checks, all passing. All 26 fixture payload hashes matched. Two compiler warnings and a disconnect traceback remain in the logs.
- [Asset lock](assets.lock.json) covers nine Qwen files and the Dolly JSONL. The checkpoint SHA-256 is `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`. Dolly matched `2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec`. Offline rehashing and all five asset verification tests passed. No weights or prompt text are redistributed.
- Keep assets under `~/kudapool-data` and builds and isolated environments under `~/kudapool-build`. [Reproduction commands](README.md#reproduce-the-baseline) run from the checkout root. Baseline results are CPU and KUDA simulator evidence only.
- The runtime, asset and reference environments are separate. The reference setup reproduced all 40 locked packages in a second environment. It loaded official PyTorch 2.15.0+cpu and Transformers 5.27.1 even with the custom package on the parent Python path. No official reference inference has run.

## Milestone 1 · Verified December 13, 2026

- The [host builder](vLLM/scripts/build_host_modules.sh) produces independent SIM and CUDA host extensions. The CUDA target links the WSL Windows driver through `libcuda.so.1`, compiles the shared operator module for `sm_120` and uses one private context with its default stream. Device operations, module lifetime and event timing stay on the owner thread. The KUDA target retains its own adapter. Every launch is synchronous.
- The NVIDIA GeForce RTX 5070 Laptop GPU reported compute capability 12.0, driver 610.74, 8,151 MiB and CUDA 13.3. The [smoke check](kudapool/backend.py) verified both aligned and odd-sized FP32 vectors, zero-fill, H2D, D2D, D2H and a real framework launch. Both targets produced 131,073 exact FP32 matches each. The negative tests rejected a hidden GPU, substituted simulator, missing build, invalid input and non-owner thread calls.
- Both extensions passed the 23 Python torch and 59 tiny vLLM compatibility tests. All 83 C checks passed in KUDA SIM. Native probe memcheck and initcheck reported zero errors. These tests cover the original hybrid policy and the backend interface.
- A fresh clone of [b12efd35](https://github.com/AhanBhatt/KudaPool/commit/b12efd35ae3f54310766b10052ad70b3df002cee) reproduced the [CUDA](kudapool/results/backend/cuda-host.json) and [SIM](kudapool/results/backend/sim.json) results with matching hashes. [Memcheck](kudapool/results/backend/memcheck.txt) reported zero leaked bytes. See the [command transcript](kudapool/results/backend/verification.txt) and [reproduction steps](README.md#verify-the-native-backend). New evidence under `kudapool/results/backend` refers to that executable source commit.

## Next action after this pause

Stop here as requested. When work resumes, begin milestone 2 in `PyTorch/libs/torch/src/device_memory.c` and its header. Use the verified owner-thread backend to warm up and release a probe, check for 4,096 MiB plus 512 MiB free, then reserve one fixed arena. Test 256-byte alignment, splitting, coalescing, categories and failure rollback. Keep `cuMemGetInfo` device snapshots separate from the runtime ledger.

No arena, shared-storage residency, paged GPU KV, Qwen inference, serving changes, QEMU validation, comparative profile, report, demo or v1 release is claimed at this checkpoint.
