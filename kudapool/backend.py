"""Identity and functional gates for the two independent Linux host builds."""

from array import array
import hashlib
from importlib import import_module
import math
import os
from pathlib import Path
import platform
import subprocess
import sys

from . import UPSTREAM

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ("sim", "cuda-host")
GPU = "NVIDIA GeForce RTX 5070 Laptop GPU"


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def output(*cmd):
    return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(backend):
    build = Path(os.environ.get("KUDAPOOL_BUILD", Path.home() / "kudapool-build"))
    out = (build / backend).resolve()
    sys.path[:0] = [str(out), str(ROOT / "PyTorch"), str(ROOT / "vLLM")]
    modules = {}
    for name in ("_torch", "_vllm"):
        expected = out / f"{name}.so"
        require(expected.is_file(), f"Missing {expected}. Build {backend} first.")
        module = import_module(name)
        require(Path(module.__file__).resolve() == expected,
                f"Unexpected {name} import from {module.__file__}")
        modules[name] = module
    return modules


def identify(requested, modules):
    core = modules["_torch"]
    info = core._backend_info()
    require(info["backend"] == requested,
            f"Requested {requested}, loaded {info['backend']}")
    extension = Path(core.__file__)
    dependencies = output("readelf", "-d", extension)
    symbols = output("nm", "-D", extension)
    links_cuda = "[libcuda.so.1]" in dependencies
    links_kuda = " kuLaunchKernel" in symbols or " kuda_sim_module_ops" in symbols
    if requested == "cuda-host":
        require(links_cuda and " cuLaunchKernel" in symbols and not links_kuda,
                "Expected the NVIDIA driver and no KUDA simulation symbols")
        require(info["device"] == GPU and info["compute_capability"] == (12, 0),
                f"Expected {GPU} sm_120, got {info['device']} {info['compute_capability']}")
        module = extension.with_name("ops.cubin")
        require(info["module"] == str(module), "Unexpected CUDA module path")
        info["nvidia_driver"] = output(
            "nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"
        ).splitlines()[0]
        info["driver_library"] = next(
            (line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
             if "/libcuda.so" in line), None)
        require(info["driver_library"], "NVIDIA driver is missing from this process")
    else:
        require(links_kuda and not links_cuda and info["module"] is None,
                "Expected the built-in KUDA simulator")
        module = extension
        for key in ("compute_capability", "driver_api_version", "toolkit_version"):
            info[key] = None
    info.update(
        upstream_commit=UPSTREAM,
        module_sha256=digest(module),
        extensions={key: {"path": mod.__file__, "sha256": digest(mod.__file__)}
                    for key, mod in modules.items()},
        python=platform.python_version(),
        system=platform.system(),
        kernel=platform.release(),
        links_libcuda=links_cuda,
        contains_ku_symbols=links_kuda,
    )
    return info


def probe(core, count):
    # Dyadic inputs make addition exact in FP32. Cover both aligned float4
    # and odd scalar paths of the upstream kernel.
    a = array("f", ((i % 1021 - 510) / 8 for i in range(count)))
    b = array("f", ((i % 251 + 1) / 16 for i in range(count)))
    expected = array("f", (x + y for x, y in zip(a, b)))
    identity = core._backend_info()
    before = identity["completed_launches"]
    zero, raw, elapsed = core._backend_add(a.tobytes(), b.tobytes())
    require(core._backend_info()["completed_launches"] == before + 1,
            "Expected exactly one completed vec_add launch")
    size = count * a.itemsize
    require(zero == bytes(size), "Device zero-fill readback failed")
    require(raw == expected.tobytes(), "FP32 kernel or copy mismatch")
    require(math.isfinite(elapsed) and elapsed >= 0, "Invalid event duration")
    if identity["backend"] == "cuda-host":
        require(elapsed > 0, "CUDA events did not measure a positive duration")
    return {
        "kernel": "vec_add", "dtype": "float32", "exact_matches": count,
        "grid": (count + 255) // 256, "block": 256, "event_ms": elapsed,
        "output_sha256": hashlib.sha256(raw).hexdigest(),
        "first_four": list(array("f", raw[:16])),
        "probe_payload_bytes": 3 * size, "zero_bytes_checked": size,
        "h2d_bytes": 2 * size, "d2d_bytes": 2 * size, "d2h_bytes": 2 * size,
    }


def check(core):
    torch = import_module("torch")
    require(Path(torch.__file__).resolve().parent == ROOT / "PyTorch/torch",
            "Expected the EwokOS torch subset")
    cases = [probe(core, count) for count in (65536, 65537)]
    # dispatch.c retains upstream CPU compatibility. A correct tensor value
    # alone cannot establish that its accelerated branch actually launched.
    x = torch.tensor([1.5, 2.0, -4.0], device="kuda")
    before = core._backend_info()["completed_launches"]
    result = torch.add(x, x).tolist()
    after = core._backend_info()["completed_launches"]
    require(after == before + 1, "torch.add failed to launch on the selected backend")
    require(result == [3.0, 4.0, -8.0], "torch.add returned the wrong values")
    return {"probes": cases, "framework_add": result, "completed_launches": after}


def run(backend, smoke):
    modules = load(backend)
    core = modules["_torch"]
    try:
        info = identify(backend, modules)
        result = {"identity": info}
        if smoke:
            result["smoke"] = check(core)
        return result
    finally:
        core._backend_close()
