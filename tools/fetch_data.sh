#!/usr/bin/env bash
# Downloads the upstream inputs tools/gen_vectors.py needs.
#
# Both files are committed under tools/data, so this only needs running to
# refresh them. The wordlist hash is checked because a silently different
# wordlist would produce a library that generates valid-looking mnemonics no
# other wallet agrees with.
set -euo pipefail
cd "$(dirname "$0")/data"

WORDLIST_SHA256=2f5eed53a4727b4bf8880d8f3f199efc90e58503646d9ff8eff3a2ed3b24dbda

curl -sSL -o english.txt \
    https://raw.githubusercontent.com/bitcoin/bips/master/bip-0039/english.txt
curl -sSL -o bip39_vectors.json \
    https://raw.githubusercontent.com/trezor/python-mnemonic/master/vectors.json

got=$(shasum -a 256 english.txt | cut -d' ' -f1)
if [ "$got" != "$WORDLIST_SHA256" ]; then
    echo "english.txt has the wrong hash: $got" >&2
    echo "expected: $WORDLIST_SHA256" >&2
    exit 1
fi
echo "ok: english.txt matches the expected hash"
