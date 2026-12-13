# KudaPool

KudaPool explores GPU residency and memory accounting in the EwokOS PyTorch
and vLLM subsets. The separate C `libllm` engine already supports persistent
device buffers. This checkout retains the [Apache 2.0 license](LICENSE) and
history of [EwokOS projects](https://github.com/MisaZhu/ewokos.projects/tree/aa3f0950dbe1b706a0bb88994633d80e05d470ce).

The [baseline](kudapool/BASELINE.md) records the original builds, inherited
failures and tiny tests. See [PROJECT_STATE.md](PROJECT_STATE.md) for current scope.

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
