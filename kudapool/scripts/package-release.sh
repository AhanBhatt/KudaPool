#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

if [[ $# != 5 ]]; then
    echo "Usage: bash kudapool/scripts/package-release.sh BENCHMARK PROFILES NATIVE_CHECKS DEMO_MP4 OUTPUT" >&2
    exit 2
fi
benchmark=$(realpath -e -- "$1")
profiles=$(realpath -e -- "$2")
checks=$(realpath -e -- "$3")
demo=$(realpath -e -- "$4")
mkdir -p -- "$5"
output=$(realpath -- "$5")
python=${PYTHON:-python3.12}
scratch=$(mktemp -d)
trap 'rm -r -- "$scratch"' EXIT

raw="$scratch/kudapool-v1.0-evidence"
mkdir -p -- "$raw/benchmark" "$raw/profiles" "$raw/native-checks" "$raw/upstream-patches"
capture_rev=$("$python" -c 'import json, sys; print(json.load(open(sys.argv[1]))["project_commit"])' \
    "$benchmark/benchmark_contract.json")
git merge-base --is-ancestor "$capture_rev" HEAD
runtime_paths=(PyTorch/include PyTorch/libs/torch PyTorch/module kuda/libs kuda/scripts \
    vLLM/module vLLM/vllm vLLM/scripts/build_host_modules.sh \
    kudapool/runtime.py kudapool/backend.py kudapool/plan.py kudapool/configs)
git diff --exit-code "$capture_rev" HEAD -- "${runtime_paths[@]}"
git diff --exit-code HEAD -- "${runtime_paths[@]}"
"$python" -m kudapool.audit_results "$benchmark" --output "$raw/benchmark-audit.json"
"$python" -m kudapool.results_markdown "$raw/benchmark-audit.json" "$raw/BENCHMARK.md"

cp -a -- "$benchmark/." "$raw/benchmark/"
for mode in eager resident; do
    for suffix in allocations.jsonl profile.json requests.jsonl steps.jsonl; do
        cp -- "$profiles/$mode-$suffix" "$raw/profiles/"
    done
    for suffix in nsys-rep sqlite; do
        cp -- "$profiles/$mode.$suffix" "$raw/profiles/"
    done
done
"$python" -m kudapool.trace_audit "$raw/profiles" > "$raw/profiles/audit.txt"
for required in budgets.json upstream-policy.json fixed-logits.json tiny-cuda-host.json tiny-sim.json \
    tiny-memcheck.txt tiny-initcheck.txt; do
    cp -- "$checks/$required" "$raw/native-checks/"
done
"$python" - "$raw/native-checks" "$capture_rev" "${runtime_paths[@]}" <<'PY'
import json
from pathlib import Path
from re import fullmatch
from subprocess import run
import sys

from kudapool.backend import GPU

checks = Path(sys.argv[1])
capture_rev = sys.argv[2]
runtime_paths = sys.argv[3:]
reports = {}
for path in checks.glob("*.json"):
    report = json.loads(path.read_text(encoding="utf-8"))
    if not report["passed"]:
        raise SystemExit(f"Failed native or simulator verification in {path.name}")
    reports[path.stem] = report

def check_cuda(identity):
    if (identity["backend"] != "cuda-host" or identity["device"] != GPU or
            identity["compute_capability"] != [12, 0] or not identity["links_libcuda"] or
            identity["contains_ku_symbols"]):
        raise SystemExit("Native verification did not use the RTX 5070 CUDA adapter")
    revision = identity["project_commit"]
    if not fullmatch(r"[0-9a-f]{40}", revision):
        raise SystemExit("Native verification has no source commit")
    run(["git", "diff", "--exit-code", capture_rev, revision, "--", *runtime_paths], check=True)

check_cuda(reports["tiny-cuda-host"]["identity"])
check_cuda(reports["upstream-policy"]["identity"])
if reports["tiny-sim"]["identity"]["backend"] != "sim":
    raise SystemExit("Simulator fixture evidence used a different backend")
budgets = reports["budgets"]["budgets"]
if [(row["arena_mib"], row["accepted"]) for row in budgets] != [(2048, False), (3072, True), (4096, True)]:
    raise SystemExit("Model arena verification did not cover the three prescribed outcomes")
for row in budgets[1:]:
    check_cuda(row["identity"])
logits = reports["fixed-logits"]
for mode in ("eager", "resident"):
    check_cuda(logits["identity"][mode])
if len(logits["comparisons"]) != 6:
    raise SystemExit("Missing real-model eager/resident logit comparisons")

for path in checks.glob("tiny-*check.txt"):
    if "ERROR SUMMARY: 0 errors" not in path.read_text(encoding="utf-8"):
        raise SystemExit(f"Missing clean sanitizer verdict in {path.name}")
PY
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name:format=duration \
    -of json "$demo" > "$raw/demo-media.json"
"$python" - "$raw/demo-media.json" <<'PY'
import json
from pathlib import Path
import sys

probe = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if not probe["streams"] or not 60 <= float(probe["format"]["duration"]) <= 90:
    raise SystemExit("The release video must contain a video stream and be 60 to 90 seconds long")
PY
"$python" -m kudapool report --results "$raw/benchmark" --profile-results "$raw/profiles" \
    --output "$output/kudapool-report.html"
mv -- "$output/summary.json" "$output/kudapool-summary.json"
git archive HEAD LICENSE assets.lock.json kudapool/results | tar -xf - -C "$raw"
bash kudapool/scripts/upstream-patches.sh "$raw/upstream-patches"
git rev-parse HEAD > "$raw/release-source.txt"
cp -- "$demo" "$output/kudapool-demo.mp4"
tar -C "$scratch" --sort=name --mtime='@0' --owner=0 --group=0 --numeric-owner \
    -cf - kudapool-v1.0-evidence | gzip -n > "$output/kudapool-v1.0-evidence.tar.gz"
(
    cd "$output"
    sha256sum kudapool-report.html kudapool-summary.json kudapool-demo.mp4 \
        kudapool-v1.0-evidence.tar.gz > SHA256SUMS
    sha256sum --check SHA256SUMS
)
