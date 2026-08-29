#!/usr/bin/env bash
# `mojo` with this project's include path, building the dependencies first.
#
#     ./tools/mojo.sh run examples/vanity.mojo
#     ./tools/mojo.sh build -o bin/vanity examples/vanity.mojo
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.pixi/bin:$PATH"
./tools/build_deps.sh
sub="$1"; shift
exec pixi run mojo "$sub" -I . -I src -I .deps "$@"
