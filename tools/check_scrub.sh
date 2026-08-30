#!/usr/bin/env bash
# Checks that wiping a seed survives optimization.
#
# Wiping a secret is a dead store -- nothing reads the value afterwards -- so
# an optimizer is entitled to delete it, and does. scrub.mojo writes through a
# volatile store to prevent that. This compiles two functions that differ only
# in how they wipe and inspects the generated assembly: the naive one should
# contain no stores, the volatile one should contain some.
#
# The same check as mojo-secp256k1's, applied to what this library holds:
# BIP-32 chain codes and BIP-39 seeds rather than scalars.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.pixi/bin:$PATH"
./tools/build_deps.sh

OUT=${TMPDIR:-/tmp}/mojo-bitcoin-scrub
mkdir -p "$OUT"

cat > "$OUT/probe.mojo" <<'MOJO'
from bitcoin.scrub import scrub_u64


@no_inline
def naive_wipe() -> UInt64:
    var a: UInt64 = 0x1111111111111111
    var b: UInt64 = 0x2222222222222222
    var c: UInt64 = 0x3333333333333333
    var d: UInt64 = 0x4444444444444444
    var out = a ^ b ^ c ^ d
    a = 0
    b = 0
    c = 0
    d = 0
    return out


@no_inline
def volatile_wipe() -> UInt64:
    var a: UInt64 = 0x1111111111111111
    var b: UInt64 = 0x2222222222222222
    var c: UInt64 = 0x3333333333333333
    var d: UInt64 = 0x4444444444444444
    var out = a ^ b ^ c ^ d
    scrub_u64(a)
    scrub_u64(b)
    scrub_u64(c)
    scrub_u64(d)
    return out


def main():
    print(naive_wipe(), volatile_wipe())
MOJO

pixi run mojo build --emit asm -I . -I src -I .deps -o "$OUT/probe.s" "$OUT/probe.mojo" 2>/dev/null

body() {
    awk -v start="$1" '
        index($0, start) > 0 { f = 1; next }
        f && /^\t?ret/ { exit }
        f { print }
    ' "$OUT/probe.s"
}

# Count store-to-memory instructions, on either architecture. On arm64 (Apple)
# a wipe is `str`/`stp`/`stur`; on x86-64 (Linux) it is a `mov` whose final
# operand is a memory reference, e.g. `movq $0, -32(%rsp)`. Matching the mov by
# "last operand is `(%...)`" is what distinguishes a store from a load in AT&T
# syntax, and keeps loads (`movq -32(%rsp), %rax`) from being miscounted.
count_stores() {
    body "$1" | awk '
        /^[[:space:]]*(str|stp|stur)[[:space:]]/ { c++; next }
        /^[[:space:]]*mov/ {
            n = split($0, parts, ",")
            if (n > 1 && parts[n] ~ /\(%/) c++
        }
        END { print c + 0 }
    '
}

naive=$(count_stores 'probe::naive_wipe()')
vol=$(count_stores 'probe::volatile_wipe()')

echo "  naive wipe   : $naive store instructions (expected 0 - deleted by the optimizer)"
echo "  scrub_u64    : $vol store instructions (expected 4 - one per value)"

if [ "$naive" -ne 0 ]; then
    echo "  unexpected: the naive wipe was not optimized away; the probe is no" >&2
    echo "  longer testing what it thinks it is" >&2
    exit 1
fi
if [ "$vol" -lt 4 ]; then
    echo "  FAILED: scrub_u64 was optimized away - secrets are not wiped" >&2
    exit 1
fi
echo "  scrubbing survives optimization"
