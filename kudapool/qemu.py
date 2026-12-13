"""Cross-link the resident operator suite and run it in EwokOS AArch64 virt."""

import argparse
from math import cos, sin
import os
from pathlib import Path
import selectors
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
PIN = "5ffa3824be53c7690e6395b3bee1ef1069c65390"


def build_guest(sdk, out, build, compiler, linker, test):
    ku = ROOT / "kuda/libs/kuda"
    pt = ROOT / "PyTorch"
    torch_src = pt / "libs/torch/src"
    sources = [
        pt / "tests" / test, *sorted(torch_src.glob("*.c")),
        *sorted((ku / "src").glob("*.c")), *sorted((ku / "ops").glob("*.cu")),
        ku / "ops/sim_kernels.c", ku / "ops/sim_perf.c",
    ]
    flags = ["-x", "c", "-std=c99", "-O2", "-fPIC", "-mno-outline-atomics", "-D__ewokos__=1"]
    for inc in (pt / "include", torch_src, ku / "include", ku / "src", ku / "ops",
                sdk / "include", build):
        flags.extend(["-I", str(inc)])
    objects = []
    for source in sources:
        if source.name == "device_cuda.c":
            continue
        object_file = build / f"{len(objects)}.o"
        sim_flag = [] if source.name == "device_kuda.c" else ["-DKUDA_SIM"]
        subprocess.run([compiler, *flags, *sim_flag, "-c", source, "-o", object_file], check=True)
        objects.append(object_file)
    subprocess.run([linker, "-Ttext=100", *objects, f"-L{sdk / 'lib'}", "--start-group",
                    "-lewoksys", "-lc", "-lgloss", "-lopenlibm", "--end-group", "-o", out],
                   check=True)


def generate_tiny(path):
    sys.path.insert(0, str(ROOT / "vLLM/tests"))
    from helpers import ref_logits, make_fixtures

    cfg = make_fixtures.CFG
    prompt = list(b"Hello from the GPU!")
    weights = make_fixtures.make_weights()
    expected, logits = [], []
    seq = list(prompt)
    for _ in range(4):
        row = ref_logits(seq, weights, rope_style="pair")
        token = max(range(len(row)), key=row.__getitem__)
        logits.append(row)
        expected.append(token)
        seq.append(token)
    labels = {"LAYERS": cfg["n_layers"], "EMBD": cfg["n_embd"], "HEADS": cfg["n_head"],
              "KV_HEADS": cfg["n_head_kv"], "HEAD_DIM": cfg["head_dim"],
              "FF": cfg["n_ff"], "VOCAB": cfg["n_vocab"], "CTX": cfg["ctx_len"],
              "PROMPT_LEN": len(prompt), "STEPS": len(expected), "TENSORS": len(weights)}
    labels["EPS"] = f"{cfg['rms_eps']}f"

    def values(xs):
        return ", ".join(float(x).hex() + "f" for x in xs)

    with path.open("w", encoding="utf-8") as file:
        for name, val in labels.items():
            print(f"#define TINY_{name} {val}", file=file)
        for i, (name, (_, data)) in enumerate(weights.items()):
            print(f"/* {name} */ static const float w{i}[] = {{", file=file)
            for start in range(0, len(data), 8):
                print(values(data[start:start + 8]) + ",", file=file)
            print("};", file=file)
        print("static const struct { const float *data; unsigned count; } tiny_weights[] = {", file=file)
        for i, (_, data) in enumerate(weights.values()):
            print(f"{{w{i}, {len(data)}}},", file=file)
        print("};", file=file)
        for name, ints in (("prompt", prompt), ("expected", expected)):
            print(f"static const int tiny_{name}[] = {{{', '.join(map(str, ints))}}};", file=file)
        print("static const float tiny_logits[][TINY_VOCAB] = {", file=file)
        for row in logits:
            print("{" + values(row) + "},", file=file)
        print("};", file=file)
        d = cfg["head_dim"]
        angles = [p / (cfg["rope_theta"] ** (2.0 * i / d))
                  for p in range(cfg["ctx_len"]) for i in range(d // 2)]
        for name, fn in (("cos", cos), ("sin", sin)):
            print(f"static const float tiny_{name}[] = {{{values(map(fn, angles))}}};", file=file)


def capture(command, log, marker):
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          stdin=subprocess.DEVNULL) as guest:
        deadline = monotonic() + 90
        try:
            with selectors.DefaultSelector() as ready:
                ready.register(guest.stdout, selectors.EVENT_READ)
                tail = b""
                while monotonic() < deadline and ready.select(max(0, deadline - monotonic())):
                    chunk = os.read(guest.stdout.fileno(), 8192)
                    if not chunk:
                        break
                    log.write(chunk)
                    log.flush()
                    window = tail + chunk
                    if marker in window:
                        print(marker.decode())
                        return
                    tail = window[-len(marker):]
        finally:
            guest.terminate()
            try:
                guest.wait(timeout=5)
            except subprocess.TimeoutExpired:
                guest.kill()
                guest.wait()
    raise RuntimeError(f"guest did not finish the resident suite, see {log.name}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ewokos", type=Path, required=True, help="pinned EwokOS tree with built virt SDK and rootfs")
    parser.add_argument("--toolchain", type=Path, required=True, help="Arm bare-metal toolchain directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    os_root = args.ewokos.resolve()
    revision = subprocess.check_output(["git", "-C", os_root, "rev-parse", "HEAD"], text=True).strip()
    if revision != PIN:
        parser.error(f"expected EwokOS revision {PIN}, got {revision}")
    virt = os_root / "porting.qemu"
    compiler = args.toolchain.resolve() / "bin/aarch64-none-elf-gcc"
    linker = args.toolchain.resolve() / "bin/aarch64-none-elf-ld"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="kudapool-qemu-") as tmp:
        build = Path(tmp)
        stage = build / "rootfs"
        shutil.copytree(virt / "system/build_aarch64", stage, symlinks=True)
        sdk = os_root / "system/build_aarch64/virt"
        build_guest(sdk, stage / "bin/kudapool-operators", build, compiler, linker,
                    "test_resident_ops.c")
        fixture = build / "fixture"
        fixture.mkdir()
        generate_tiny(fixture / "tiny_fixture.h")
        build_guest(sdk, stage / "bin/kudapool-tiny", fixture, compiler, linker,
                    "test_qemu_tiny.c")
        init = stage / "etc/init.rd"
        text = init.read_text(encoding="utf-8")
        session = "@/bin/bgrun /bin/session -r -t /dev/tty0"
        if session not in text:
            raise RuntimeError("could not locate the console session in the staged rootfs")
        init.write_text(text.replace(session, session + " /bin/kudapool-operators /bin/kudapool-tiny",
                                     1), encoding="utf-8")
        image = build / "root.img"
        with image.open("wb") as disk:
            disk.truncate(128 * 1024 * 1024)
        subprocess.run(["mke2fs", "-q", "-F", "-t", "ext3", "-b", "4096", "-I", "128",
                        "-d", stage, image], check=True)
        command = ["qemu-system-aarch64", "-M", "virt,highmem=on,gic-version=3,accel=tcg",
                   "-cpu", "max", "-smp", "4", "-m", "1024", "-display", "none",
                   "-serial", "stdio", "-monitor", "none", "-nic", "none",
                   "-kernel", str(virt / "kernel/kernel8.img"),
                   "-drive", f"file={image},format=raw,id=blk0,if=none",
                   "-device", "virtio-blk-device,drive=blk0"]
        with args.output.open("wb") as log:
            log.write(f"EwokOS revision {revision}\n".encode())
            log.write(subprocess.check_output([compiler, "--version"]))
            log.write(subprocess.check_output(["qemu-system-aarch64", "--version"]))
            capture(command, log, b"KudaPool EwokOS tiny prefill and decode passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
