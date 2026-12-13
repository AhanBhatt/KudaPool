# KudaPool project state

The requested first pass stops after milestones 0 and 1 of the December 12, 2026 build specification (SHA-256 `4ae55f4c15cd91fa9d36702abb607d8fd7544bb1c4bd241d9ee8cd7850269f11`). Work in the `kudapool` branch of [AhanBhatt/KudaPool](https://github.com/AhanBhatt/KudaPool). The Windows checkout is `D:\Projects\KudaPool`, available at `/mnt/d/Projects/KudaPool` in Ubuntu WSL2.

## Milestone 0 · Verified December 13, 2026

- [upstream-baseline](https://github.com/AhanBhatt/KudaPool/tree/upstream-baseline) points to [MisaZhu/ewokos.projects aa3f0950dbe1b706a0bb88994633d80e05d470ce](https://github.com/MisaZhu/ewokos.projects/commit/aa3f0950dbe1b706a0bb88994633d80e05d470ce). All 426 commits through the pin and the original Apache 2.0 [LICENSE](LICENSE) are preserved. The remote `upstream` tracks that project.
- [Original host test evidence](kudapool/BASELINE.md) comes from a fresh archive of the pin. Three strict C99 builds failed on missing POSIX clock declarations. Through the upstream `CC` override, `-D_POSIX_C_SOURCE=200809L` enabled 83 C checks, 23 Python tests, 59 vLLM tests and 13 protocol checks, all passing. All 26 fixture payload hashes matched. Two compiler warnings and a disconnect traceback remain in the logs.
- [Asset lock](assets.lock.json) covers nine Qwen files and the Dolly JSONL. The checkpoint SHA-256 is `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`. Dolly matched `2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec`. Offline rehashing and all five asset verification tests passed. No weights or prompt text are redistributed.
- Keep assets under `~/kudapool-data` and builds and isolated environments under `~/kudapool-build`. [Reproduction commands](README.md#reproduce-the-baseline) run from the checkout root. Baseline results are CPU and KUDA simulator evidence only.
- The runtime, asset and reference environments are separate. The reference setup reproduced all 40 locked packages in a second environment. It loaded official PyTorch 2.15.0+cpu and Transformers 5.27.1 even with the custom package on the parent Python path. No official reference inference has run.

## Next action

Verify separate SIM and CUDA Driver API host extensions with a synchronous timed shared FP32 kernel, device identity, copy checks and hard failure on backend mismatch. Stop after recording that milestone. No resident inference, benchmark or release has been validated.
