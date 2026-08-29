# CLAUDE.md

Notes for working in this repository. The README is for users of the library;
this is for whoever is changing it.

## What this is

A BIP-39 / BIP-32 wallet built on [mojo-secp256k1][dep], plus a vanity address
search that exists to be run on a GPU and on a CPU side by side.

Three things it does:

1. generate a seed phrase from kernel randomness (`rng.mojo`, `bip39.mojo`);
2. derive key pairs down a derivation path (`bip32.mojo`);
3. find addresses of a given seed containing a substring, on the CPU
   (`vanity.mojo`) or the GPU (`vanity_gpu.mojo`).

Everything the curve does comes from the dependency. This repository adds the
primitives it does not have — SHA-512, RIPEMD-160, Base58, Bech32 — and the
wallet layers above them.

[dep]: https://github.com/AlexBrou/mojo-elipticcurvecryptography

## How the dependency works

There is no Mojo package registry. `pixi` handles the toolchain (`mojo`, `max`)
and nothing else; for Mojo libraries the only mechanism is `mojo precompile`,
which produces a `.mojopkg` you put on the include path.

So the dependency arrives in two steps:

```
vendor/mojo-secp256k1/          git submodule, the pinned source
  vendor/mojo-sha256/           its own submodule, pulled recursively
        |
        |  tools/build_deps.sh   ("mojo precompile")
        v
.deps/secp256k1.mojopkg         gitignored build artifacts
.deps/sha256.mojopkg
        |
        v
mojo run -I .deps               imports look like an installed dependency
```

**The `.mojopkg` files are never committed.** `mojo precompile --help` is
explicit that a package is tied to the compiler version that produced it and
errors when loaded by a different one. A committed package would break on the
next Mojo release. The pinned *source* is the dependency; the package is a
local build artifact, like an object file.

`tools/build_deps.sh` stamps the submodule commit and the compiler version and
rebuilds only when either changes. `tools/mojo.sh` calls it, so every command
below is safe to run on a fresh clone.

## Commands

```
git submodule update --init --recursive   # required
./tools/build_deps.sh                     # "install" the dependency
./run_tests.sh                            # everything
./tools/mojo.sh run examples/wallet.mojo  # generate a wallet
./tools/mojo.sh run examples/vanity.mojo -- --target sat
./tools/mojo.sh run bench/bench.mojo      # CPU benchmarks, stage by stage
./tools/mojo.sh run bench/bench_gpu.mojo  # GPU vs CPU
BITCOIN_SKIP_GPU=1 ./run_tests.sh         # skip the kernel test
./tools/check_format.sh                   # mojo format, as a check
./tools/check_warnings.sh                 # compiler warnings as errors
./tools/check_scrub.sh                    # secrets really are wiped
python3 tools/gen_vectors.py              # regenerate tests/vectors/
python3 tools/fetch_data.sh               # refresh the upstream inputs
```

`tools/mojo.sh <subcommand> ...` is `mojo` with `-I . -I src -I .deps`. Use it
rather than bare `mojo`; the include path is the usual cause of a confusing
"unable to locate module".

## Layout

```
src/bitcoin/
  rng.mojo          getentropy(2). The only source of randomness. Read it first.
  sha512.mojo       SHA-512, HMAC-SHA512, PBKDF2. GPU-safe by construction.
  sha512_constants.mojo   generated, not transcribed
  ripemd160.mojo    the other half of HASH160. GPU-safe.
  encoding.mojo     Base58Check and Bech32, readable versions
  address.mojo      P2PKH / P2SH-P2WPKH / P2WPKH, WIF, Network
  addrfast.mojo     the same encodings with no heap, for the search loops
  bip39.mojo        mnemonic <-> entropy, mnemonic -> seed
  wordlist.mojo     the 2048 English words, generated from the BIP
  bip32.mojo        master key, CKDpriv, path parsing, xprv/xpub
  vanity.mojo       ChainKey, VanityTarget, the CPU search
  vanity_gpu.mojo   the fused kernel and its host driver
  gpu_scalar.mojo   scalar add mod n in 32-bit limbs, for the kernel
  scrub.mojo        volatile wipes
tools/gen_vectors.py      an independent pure-Python reference
tests/vectors/            what it emits, committed
vendor/mojo-secp256k1/    git submodule
```

## The invariant that matters

**Nothing is ever checked against itself.** Every expected value in
`tests/vectors/` comes from somewhere else:

* OpenSSL, via Python's `hashlib`, for SHA-512, HMAC, PBKDF2, RIPEMD-160;
* the published BIP-32, BIP-39 (Trezor), BIP-49, BIP-84 and BIP-173 vectors;
* a small pure-Python secp256k1 + BIP-32 at the top of `tools/gen_vectors.py`
  for the bulk address and derivation vectors.

That last one shares no code with the Mojo port, which is the whole point. It
was checked first: it reproduces all 34 extended keys in the BIP-32 text
exactly before being used as an oracle for anything else.

If you change an algorithm, the vectors are the oracle. Extend
`gen_vectors.py` and regenerate rather than writing expected values by hand.

`addrfast.mojo` gets a second layer: `tests/test_addrfast.mojo` checks it
against `address.mojo` on every vector, so the fast path cannot silently
diverge from the readable one. This is the same discipline `gpu32.mojo` follows
in the dependency, and it is what will let a GPU kernel bug be told apart from
an arithmetic bug.

## Where the time goes

Measured on an Apple M5 Pro, one core, `bench/bench.mojo`:

| stage | per address |
|---|---:|
| `child_secret` — one HMAC-SHA512 | 1.6 us |
| `k*G` | 6.6 us |
| HASH160 + bech32 | 0.4 us |
| **total** | **8.7 us — about 113k addresses/second** |

**`k*G` is 76% of it.** That is the case for the GPU.

That breakdown is also what dictated the kernel's shape. Offloading only `k*G`
and leaving the HMAC-SHA512 on the host would have capped the whole pipeline at
8.7/1.6 = **5.4x** by Amdahl, however fast the device is. So `kernel_vanity`
derives the child scalar itself, which means SHA-512 running on the GPU — the
reason `sha512.mojo` and `ripemd160.mojo` are written to the GPU-safe rules.
Measured end to end it reaches **12.2x**, which would have been unreachable the
other way.

## Traps this project has already hit

**`String.find` is broken past 64 KiB.** A single-byte needle beyond byte
65536 is reported at `index % 65536` — a phantom match, silently. `String.split`
is built on it, so a long line comes back cut into 65535-byte pieces with every
later column shifted, and the failure looks like a hash bug. Cause is a
`UInt16` cast of the loop index in `_memchr_impl`. `tools/mojo_memchr_bug_repro.mojo`
demonstrates it; `gen_vectors.py` keeps every vector line under 60000 bytes as
the workaround. Written up in `../MOJO_ISSUE_memchr_truncation.md`.

**`TestSuite` prints milliseconds, not seconds.** `Summary [ 165.667 ]` is
165 ms. This cost an hour of chasing a performance problem that did not exist.

**GPU work needs the Metal Toolchain installed.** Xcode alone is not enough;
without `xcodebuild -downloadComponent MetalToolchain` every kernel fails with
"Metal Compiler failed to compile metallib", including the dependency's own
GPU tests. The error names nothing useful — check `xcrun metal --version`.

**Benchmarks measuring nothing.** Same trap the dependency documents: with a
loop-invariant input the optimizer hoists the call out of the timing loop.
Every loop in `bench/` chains its output into the next input and prints a
checksum. Keep it that way.

**A vanity search that allocates is not a baseline.** `address.mojo` costs
1.07 us per address, `addrfast.mojo` 0.20 us, for the same string. Benchmarking
a GPU against a CPU baseline that spends its time in `malloc` would flatter the
GPU by 5x for no reason. The search loop allocates nothing until it finds
something.

## The GPU kernel

`kernel_vanity` is one thread per derivation index, doing everything:

    HMAC-SHA512 -> scalar add -> k*G -> inversion -> HASH160 -> encode -> match

and writing back one byte. The alternative — `k*G` on the device, finish on the
host — has to ship 96 bytes of Jacobian coordinates per candidate, which for a
million candidates is 96 MB of traffic to find two addresses.

Three things make it work:

* **The HMAC key is constant across the batch.** The chain code never changes,
  so `_params` precomputes the two SHA-512 states that `ipad` and `opad`
  produce and uploads them. Each thread then does **two** compressions rather
  than a full HMAC's four. This is most of why the kernel is not
  SHA-512-bound.
* **The message is one block.** 33 bytes of parent pubkey plus a 4-byte index
  is 37 bytes, which pads into a single SHA-512 block.
* **Everything downstream already compiled for Metal**, because `sha512.mojo`,
  `ripemd160.mojo` and `addrfast.mojo` were written to those rules from the
  start rather than retrofitted.

Things to keep:

* **`_self_test` is not optional.** Metal silently skips a launch it cannot
  host and leaves the output zeroed. For this kernel a zeroed output means "no
  address matched", which is the *expected* result almost every time — so
  without a positive known-answer test, a kernel that never runs is
  indistinguishable from a search that found nothing. The test requires
  precisely index 7 of a fixed chain to be flagged.
* **Every hit is re-derived on the CPU before it is reported.** One derivation
  per hit costs nothing, and it means a kernel bug surfaces as a raised error
  rather than as an address that does not exist.
* **`gpu_scalar.mojo` is tested on the CPU** against the dependency's `Scalar`.
  It is the only arithmetic written specifically for the kernel, so ruling it
  out first is what makes a kernel disagreement a kernel problem.

Measured on an M5 Pro: `block_dim` 32 gives 1.39 M/s, 16 gives 0.70 M/s, and
64 through 256 are within noise of 32. The dependency's choice of 32 holds
here. The benchmark re-measures it and flags any block size whose hit count
disagrees, since a size Metal declines to run reports zero hits rather than an
error.

## Mojo specifics

Beyond what the dependency's CLAUDE.md already lists:

- `ord()` does not exist. Use the byte literal and a comment: `0x31  # "1"`.
- Strings cannot be sliced positionally: `s[byte=a:b]`, not `s[a:b]`.
- `String(s[byte=0:n])` where the result is assigned back to `s` is an aliasing
  error. Bind a temporary first.
- `str.split(" ")` yields `StringSlice`, not `String`. `String(x.strip())`
  gives back a slice too — wrap twice: `String(String(part).strip())`.
- SIMD vector lengths must be powers of two. RIPEMD-160's five-word state is an
  `Array[UInt32, 5]`, not a `SIMD`.
- `materialize[...]` needs a literal in the parameter list. A `var` holding a
  list will not do, even a comptime-known one.
- Passing two fields of the same tuple into one call aliases. Bind them to
  separate locals first.
- Shifts want matching types: `x >> UInt32(i)`, not `x >> i`.
- `external_call` is in `std.ffi`, not `std.sys.ffi`.
- `argv()` is in `std.sys`, and includes the `--` separator.
- `where` is a local variable name the **compiler accepts and `mojo format`
  refuses to parse** — `error: cannot format ...: Cannot parse`, pointing at
  the declaration. The reserved-word list the dependency documents (`fn`,
  `out`, `ref`, `var`) is the compiler's; the formatter's is larger. If
  `check_format.sh` fails on a line that builds cleanly, suspect the
  identifier before the syntax.

## Security notes

`rng.mojo` is the file that decides whether a wallet generated here is safe.
It calls `getentropy(2)` and raises on failure — there is deliberately no
fallback, because a silent downgrade to something weaker is the failure that
costs someone their coins. Do not add one.

Seeds, chain codes and private keys are wiped with volatile stores
(`scrub.mojo`); `tools/check_scrub.sh` proves the optimizer keeps them.

What is *not* claimed: this is not constant time end to end, and it has not
been audited. The dependency keeps its own scalar and field operations
branch-free, but the code here — Base58 long division, Bech32, the wordlist
binary search — branches on data. For key generation and address derivation
that is the normal trade-off; do not extend this into signing on a machine
where an attacker can measure it.

The GPU path, when it lands, will be variable time by design and for public
data, exactly as the dependency's is.

## Not implemented

Taproot / P2TR (needs x-only keys and BIP-341 tweaking, which the dependency
does not expose), CKDpub and watch-only derivation, non-English wordlists,
transaction building or signing.

Wanted, in rough order of value:

* **Batch inversion in threadgroup memory.** Each kernel thread currently
  inverts its own `z` by Fermat exponentiation, about 40% on top of `k*G`. A
  Montgomery trick across the 32 threads of a block would turn 32 inversions
  into one plus a few multiplies. This is the largest single win left.
* **Multi-core CPU search**, so the comparison is against a whole CPU rather
  than one core of it. The current 12.2x is honest but flatters the GPU to
  anyone who reads it as "GPU versus this machine".
* **Resumable searches**, so a long run can be stopped and restarted at an
  index rather than from zero.
