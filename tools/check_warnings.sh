#!/usr/bin/env bash
# Treats compiler warnings as failures.
#
# Mojo has no separate linter; the compiler is it. Warnings here mean unused
# assignments, deprecated APIs and similar.
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.pixi/bin:$PATH"
./tools/build_deps.sh || exit 1

OUT=${TMPDIR:-/tmp}/mojo-bitcoin-warn
mkdir -p "$OUT"
INC="-I . -I src -I .deps"

found=0
check() {
    local f="$1"
    local log="$OUT/$(basename "$f").log"
    if ! pixi run mojo build $INC -o "$OUT/out.bin" "$f" > "$log" 2>&1; then
        echo "FAILED to build $f"
        tail -20 "$log"
        found=1
        return
    fi
    if grep -q "warning:" "$log"; then
        echo "warnings in $f:"
        grep -A2 "warning:" "$log" | head -30
        found=1
    fi
}

for f in tests/test_*.mojo bench/bench.mojo examples/*.mojo; do
    [ -f "$f" ] && check "$f"
done

if [ $found -ne 0 ]; then
    echo "compiler warnings found" >&2
    exit 1
fi
echo "no compiler warnings"
