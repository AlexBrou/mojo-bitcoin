#!/usr/bin/env bash
# Runs every Mojo test module. Vector files are resolved relative to the repo
# root, so this must be run from there.
set -uo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.pixi/bin:$PATH"

if [ ! -f vendor/mojo-secp256k1/src/secp256k1/__init__.mojo ]; then
    echo "vendor/mojo-secp256k1 is missing. Run:" >&2
    echo "    git submodule update --init --recursive" >&2
    exit 1
fi

# Builds .deps/*.mojopkg if the pinned commit or the compiler has changed.
./tools/build_deps.sh || exit 1

# The GPU tests need a Metal or CUDA device. Set BITCOIN_SKIP_GPU=1 where there
# is none. On macOS that also means the Metal Toolchain component must be
# installed -- `xcodebuild -downloadComponent MetalToolchain` -- without which
# every kernel fails to compile.
failed=0
for t in tests/test_*.mojo; do
    # Only the kernel test needs a device. test_gpu_scalar.mojo checks the
    # kernel's arithmetic on the CPU and must always run.
    case "$t" in
        tests/test_vanity_gpu.mojo | tests/test_pinning_gpu.mojo)
            if [ "${BITCOIN_SKIP_GPU:-0}" = "1" ]; then
                echo "=== $t (skipped: BITCOIN_SKIP_GPU=1)"
                continue
            fi
            ;;
    esac
    echo "=== $t"
    if ! pixi run mojo run -I . -I src -I .deps "$t" "$@"; then
        failed=1
    fi
done

# Seeds and private keys are wiped with volatile stores; check the optimizer
# keeps them.
echo "=== tools/check_scrub.sh (secret scrubbing)"
if ! ./tools/check_scrub.sh; then
    failed=1
fi

if [ $failed -ne 0 ]; then
    echo "SOME TESTS FAILED"
    exit 1
fi
echo "ALL TESTS PASSED"
