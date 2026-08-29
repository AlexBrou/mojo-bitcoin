#!/usr/bin/env bash
# Precompiles the vendored source dependencies into .deps/*.mojopkg.
#
# This is the "install" step. Everything after it imports `secp256k1` and
# `sha256` through a single `-I .deps`, with no idea that vendor/ exists.
#
# The .mojopkg files are deliberately NOT committed: `mojo precompile` says so
# itself — a package is tied to the compiler version that produced it and
# errors when loaded by a different one. The pinned *source* is the dependency;
# the package is a local build artifact, like an object file.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.pixi/bin:$PATH"

SRC=vendor/mojo-secp256k1
SHA=$SRC/vendor/mojo-sha256

if [ ! -f "$SRC/src/secp256k1/__init__.mojo" ] || [ ! -f "$SHA/src/sha256/__init__.mojo" ]; then
    echo "the vendored sources are missing. Run:" >&2
    echo "    git submodule update --init --recursive" >&2
    exit 1
fi

# Rebuild only when the pinned commit or the compiler changes; precompiling
# both packages takes a few seconds and every mojo.sh call goes through here.
STAMP=.deps/.stamp
WANT="$(git -C "$SRC" rev-parse HEAD)-$(pixi run mojo --version)"
if [ "${1:-}" != "-f" ] && [ -f "$STAMP" ] && [ "$(cat "$STAMP")" = "$WANT" ]; then
    exit 0
fi

mkdir -p .deps
echo "building .deps/sha256.mojopkg"
pixi run mojo precompile "$SHA/src/sha256" -o .deps/sha256.mojopkg -I "$SHA/src"
echo "building .deps/secp256k1.mojopkg"
pixi run mojo precompile "$SRC/src/secp256k1" -o .deps/secp256k1.mojopkg \
    -I "$SRC/src" -I "$SHA/src"
echo "$WANT" > "$STAMP"
