#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

if [[ $# != 1 ]]; then
    echo "Usage: bash kudapool/scripts/upstream-patches.sh OUTPUT_DIRECTORY" >&2
    exit 2
fi
pin=aa3f0950dbe1b706a0bb88994633d80e05d470ce
target=$(git rev-parse HEAD)
mkdir -p -- "$1"
output=$(realpath -- "$1")
scratch=$(mktemp -d)
trap 'rm -r -- "$scratch"' EXIT

# The fixture ZIP was regenerated with identical arrays during testing. The
# release keeps the original binary, so exclude the re-zip and restoration.
scope=(PyTorch kuda vLLM ':!vLLM/tests/fixtures/npz/tiny.npz')
git format-patch --no-signature --zero-commit --output-directory "$scratch" \
    "$pin..$target" -- "${scope[@]}" > "$scratch/series"
export GIT_INDEX_FILE="$scratch/index"
git read-tree "$pin"
while IFS= read -r patch; do
    git apply --cached "$patch"
done < "$scratch/series"
git diff --cached --quiet "$target" -- PyTorch kuda vLLM

while IFS= read -r patch; do
    cp -- "$patch" "$output/"
done < "$scratch/series"
printf '%s\n' "$pin" > "$output/upstream-base.txt"
printf '%s\n' "$target" > "$output/release-source.txt"
echo "Verified core patches against $target and exported them to $output"
