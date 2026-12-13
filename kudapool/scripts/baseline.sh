#!/usr/bin/env bash
# Capture the unmodified upstream host tests in an independent source tree.
set -euo pipefail
unset PYTHONPATH PYTHONHOME
export LC_ALL=C.UTF-8 PYTHONHASHSEED=0 CC=cc
pin=aa3f0950dbe1b706a0bb88994633d80e05d470ce
repo=$(cd "$(dirname "$0")/../.." && pwd)
build=${KUDAPOOL_BUILD:-$HOME/kudapool-build}
[[ $build = /* ]] || { echo 'Set KUDAPOOL_BUILD to an absolute Linux path' >&2; exit 2; }
export PYTHON="$build/venvs/runtime/bin/python"
if [[ ! -x "$PYTHON" ]]; then
    bash "$repo/kudapool/scripts/setup-runtime.sh"
fi
mkdir -p "$build/baseline"
run=$(mktemp -d "$build/baseline/run.XXXXXXXX")
out=$run/results
mkdir "$run/src" "$out"
printf 'Baseline results in %s\n' "$out"
cd "$repo"
{
    set -x
    date -u +%FT%TZ
    git --version
    git rev-parse "$pin^{commit}" "$pin^{tree}"
    git archive "$pin" PyTorch vLLM kuda llm data/test/pytorch LICENSE | tar -xf - -C "$run/src"
    cd "$run/src"
    sha256sum LICENSE vLLM/scripts/make_fixtures.py vLLM/tests/helpers.py
    grep '^PRETTY_NAME=' /etc/os-release
    uname -srm
    "$CC" --version
    "$PYTHON" --version
    "$PYTHON" -Im pip freeze --all
    dpkg-query -W python3.12-dev python3.12-venv
    set +x
} > "$out/environment.txt" 2>&1

# Compare regenerated fixtures with the original tree. Zip timestamps vary,
# so hash the actual named NPY payloads inside tiny.npz separately.
fixture_hashes() {
    sha256sum vLLM/tests/fixtures/{gguf/tiny.gguf,hf/*,npz/config.json}
    "$PYTHON" - <<'PY'
from hashlib import sha256
from zipfile import ZipFile

path = "vLLM/tests/fixtures/npz/tiny.npz"
with ZipFile(path) as weights:
    for entry in weights.infolist():
        print(f"{sha256(weights.read(entry)).hexdigest()}  {path}!{entry.filename}")
PY
}
fixture_hashes > "$out/pinned-fixtures.txt"

capture() {
    local name=$1 code=0
    shift
    {
        printf '$ CC=%q PYTHON=%q ' "$CC" "$PYTHON"
        if [[ -v PYTHONPATH ]]; then printf 'PYTHONPATH=%q ' "$PYTHONPATH"; fi
        printf '%q' "$1"
        printf ' %q' "${@:2}"
        printf '\n'
        "$@" || code=$?
        printf '\nexit_code=%d\n' "$code"
    } > "$out/$name.txt" 2>&1
    printf '%s exit_code=%d\n' "$name" "$code"
    return "$code"
}

# The upstream HTTP script owns port 8093 and a fixed log name.
server_log=/tmp/vllm_openai_test.log
if [[ -L $server_log || ( -e $server_log && ! -O $server_log ) ]]; then
    echo "Unsafe upstream log destination: $server_log" >&2
    exit 1
fi
"$PYTHON" -c 'import socket; s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(("", 8093))'

# glibc hides POSIX clocks in strict C99 mode. Preserve the exact failure
# from each original script first, including the compiler diagnostics.
for name in torch-c vllm openai; do
    case $name in
        torch-c) script=PyTorch/scripts/run_host_selftest.sh ;;
        vllm) script=vLLM/scripts/run_host_selftest.sh ;;
        openai) script=vLLM/scripts/test_openai.sh ;;
    esac
    if ! capture "original-$name" bash -x "$script"; then
        grep -q 'backend_sim.c:.*error:.*CLOCK_MONOTONIC' "$out/original-$name.txt" ||
            { echo "Unexpected compiler or test failure in $name" >&2; exit 1; }
    fi
done
export CC='cc -D_POSIX_C_SOURCE=200809L'
failed=0
capture torch-c bash -x PyTorch/scripts/run_host_selftest.sh || failed=1
capture vllm bash -x vLLM/scripts/run_host_selftest.sh || failed=1
export PYTHONPATH="$PWD/vLLM/tests/host_build:$PWD/PyTorch:$PWD/vLLM"
capture torch-python "$PYTHON" -m unittest discover -s data/test/pytorch -v || failed=1
unset PYTHONPATH
capture openai bash -x vLLM/scripts/test_openai.sh || failed=1
cp "$server_log" "$out/openai-server.txt"
fixture_hashes > "$out/generated-fixtures.txt"
diff -u "$out/pinned-fixtures.txt" "$out/generated-fixtures.txt"

# unittest may exit successfully when all tests were skipped (missing torch).
(( failed == 0 )) || exit 1
grep -Fx 'kuda device: EwokOS KUDA sim (CPU)' "$out/torch-c.txt"
grep -Fx 'torch selftest: 83 passed, 0 failed' "$out/torch-c.txt"
grep '^Ran 23 tests in ' "$out/torch-python.txt"
grep '^Ran 59 tests in ' "$out/vllm.txt"
grep -Fxq 'OK' "$out/torch-python.txt"
grep -Fxq 'OK' "$out/vllm.txt"
grep -Fx 'openai protocol: 13 passed, 0 failed' "$out/openai.txt"
echo "All four CPU/SIM suites passed with the POSIX compiler flag. Fixture payloads match the pin."
