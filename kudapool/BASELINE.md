# Original tiny tests

KudaPool starts at [MisaZhu/ewokos.projects `aa3f0950`](https://github.com/MisaZhu/ewokos.projects/commit/aa3f0950dbe1b706a0bb88994633d80e05d470ce).
These measurements cover the upstream CPU and KUDA simulator paths on Ubuntu 24.04.3 under WSL2, with GCC 13.3 and CPython 3.12.3. The [environment log](results/baseline/environment.txt) records the full commit and tree IDs, tool versions, license hash, fixture generator and oracle hashes. CUDA and EwokOS guest execution require separate checks.

## Reproduce

Use a full-history checkout with Git, Bash, `build-essential`, `python3.12-dev` and `python3.12-venv`. Run from the checkout root in WSL.

```bash
bash kudapool/scripts/setup-runtime.sh
bash kudapool/scripts/baseline.sh
```

The [runtime lock](requirements/runtime.txt) covers the isolated Python environment. The framework uses the standard library and local C extensions. The runner clears inherited Python paths and uses `git archive` to extract only the pinned code and tests into a new directory under `$HOME/kudapool-build/baseline`. Override `KUDAPOOL_BUILD` with an absolute Linux path to relocate it. The runner prints the results directory and leaves the working tree and previous runs intact.

The upstream protocol script briefly starts a tiny model server on `0.0.0.0:8093` and replaces `/tmp/vllm_openai_test.log`. Run one copy at a time in an isolated development environment.

## Inherited build failure

All three original shell scripts exited 1 before testing with their default `cc -std=c99` on this host. The KUDA simulator's [timing code](https://github.com/MisaZhu/ewokos.projects/blob/aa3f0950dbe1b706a0bb88994633d80e05d470ce/kuda/libs/kuda/src/backend_sim.c#L335-L355) requires POSIX declarations for `struct timespec`, `clock_gettime` and `CLOCK_MONOTONIC`. The unmodified compiler runs are preserved for [PyTorch C](results/baseline/original-torch-c.txt), [vLLM](results/baseline/original-vllm.txt) and [HTTP](results/baseline/original-openai.txt).

The second pass supplies `CC='cc -D_POSIX_C_SOURCE=200809L'` through the original scripts' compiler override. The source, tests, fixture generator and numerical thresholds remain unchanged.

| Host suite and transcript | Passed | Failed | Skipped |
| --- | ---: | ---: | ---: |
| [PyTorch C checks](results/baseline/torch-c.txt) | 83 | 0 | 0 |
| [PyTorch Python tests run on the host](results/baseline/torch-python.txt) | 23 | 0 | 0 |
| [vLLM tiny tests](results/baseline/vllm.txt) | 59 | 0 | 0 |
| [OpenAI protocol checks](results/baseline/openai.txt) | 13 | 0 | 0 |

The runner checks the reported counts, the simulator identity and both Python suites' unqualified `OK` results. Missing torch can otherwise produce a successful exit with all Python tests skipped. The vLLM suite includes comparisons against the upstream pure-Python prefill and decode oracle at absolute tolerance `1e-3`, plus CPU versus KUDA simulation, preemption, batching and prefix-cache checks.

The two-layer fixture generator uses seed 42. [Regenerated payload hashes](results/baseline/generated-fixtures.txt) match the [pinned payload hashes](results/baseline/pinned-fixtures.txt). The comparison includes each of the 21 named arrays inside the NPZ archive because ZIP modification timestamps vary between runs.

Two GCC warnings remain visible in the vLLM transcript. GCC flags a possible uninitialized `pm` read at `attention_decode_gqa.cu:512` and a possible oversized allocation at `tok.c:417`. The [HTTP server log](results/baseline/openai-server.txt) also records a broken pipe when the test disconnects early. The subsequent models request succeeded. That test checks server survival only. It does not verify cancellation or memory reclamation.
