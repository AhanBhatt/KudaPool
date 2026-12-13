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
"$python" - "$raw/native-checks" <<'PY'
import json
from pathlib import Path
import sys

checks = Path(sys.argv[1])
for path in checks.glob("*.json"):
    if not json.loads(path.read_text(encoding="utf-8"))["passed"]:
        raise SystemExit(f"Failed native or simulator verification in {path.name}")
for path in checks.glob("tiny-*check.txt"):
    if "ERROR SUMMARY: 0 errors" not in path.read_text(encoding="utf-8"):
        raise SystemExit(f"Missing clean sanitizer verdict in {path.name}")
PY
"$python" -m kudapool.report --results "$raw/benchmark" --profile-results "$raw/profiles" \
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
