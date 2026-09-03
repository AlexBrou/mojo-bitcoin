# CLAUDE.md

Notes for working in this repository. The README is for users of the library;
this is for whoever is changing it. `NEXT.md` is the current state of play and
the backlog — read that first if you are picking the project up.

## What this is

A BIP-39 / BIP-32 wallet built on [mojo-secp256k1][dep], plus a vanity address
search that exists to be run on a GPU and on a CPU side by side.

Three things it does:

1. generate a seed phrase from kernel randomness (`rng.mojo`, `bip39.mojo`);
2. derive key pairs down a derivation path (`bip32.mojo`);
3. find addresses of a given seed containing a substring, on the CPU
   (`vanity.mojo`) or the GPU (`vanity_gpu.mojo`);
4. solve a QSB transaction-pinning puzzle (`pinning.mojo`, `pinning_gpu.mojo`)
   — the proof of work behind the first quantum-safe Bitcoin spend.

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
./tools/mojo.sh run bench/bench_gpu.mojo  # vanity: GPU vs CPU
./tools/mojo.sh run bench/bench_pinning.mojo   # QSB pinning: GPU vs CPU
./tools/mojo.sh run examples/qsb_pinning.mojo -- --gpu --level 3
cd examples/node && npm install && node verify_pinning.js ../../qsb_pinning.json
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

**This targets a pinned nightly, not stable.** `pixi.toml` uses
`conda.modular.com/max-nightly` and pins `max = "==26.6.0.dev2026083005"`,
which is Mojo `1.1.0.dev2026083005`. The nightly is what makes the NVIDIA GPU
backend available; the exact pin keeps the `.mojoc` dependency artifacts
reproducible, since a package is tied to the compiler that produced it.

That choice changes the language rules that apply here, so check them against
the nightly rather than against 1.0.0: `read` is a hard error rather than a
deprecation, `InlineArray` is gone in favour of `Array`, the unprefixed raw
memory functions (`memcpy`, `memset`) are removed, and `mojo precompile`
writes `.mojoc`. Run `pixi run mojo --version` before assuming any of this.

The two sibling repositories are different: `mojo-secp256k1` and `mojo-sha256`
both track the release channel and build against Mojo 1.0.0. Code shared with
them has to compile on both.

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
  gpu_scalar.mojo   scalar arithmetic in 32-bit limbs, for the kernels
  sighash.mojo      legacy SIGHASH_ALL and the midstate shortcut
  der.mojo          the hash-to-signature predicate, and its graduated form
  pinning.mojo      QSB transaction pinning, CPU
  pinning_gpu.mojo  the pinning kernel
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

## QSB transaction pinning

Phase one of [Quantum-Safe Bitcoin][qsb] (Levy, 2026), the scheme behind the
first quantum-safe Bitcoin spend. Only the pinning search is here; the digest
rounds and transaction assembly are not — see "Not implemented".

[qsb]: https://github.com/avihu28/Quantum-Safe-Bitcoin-Transactions

**The idea.** The locking script hardcodes a signature `(r, s)`. Because it is
fixed, the public key that satisfies `OP_CHECKSIG` is not chosen by the spender
but *determined* by the transaction's sighash, through ordinary ECDSA
recovery — no secret involved. The script then takes `OP_RIPEMD160` of that key
and requires the 20 bytes to parse as a DER signature, which happens with
probability 2^-46.4. Changing the transaction changes the key, changes the
hash, and breaks the puzzle. A quantum adversary who recovers the private key
with Shor still has to redo a RIPEMD-160 pre-image search to redirect the
funds.

**Why a candidate is cheap.** Recovery is normally a two-point `ecmult`, but
with `(r, s)` fixed it collapses to

    Q = r^-1 (sR - zG) = A - z*B,   A = (r^-1 s) R,   B = r^-1 G

so a candidate is one fixed-base multiplication plus one addition.

**Two keys per sighash.** ECDSA recovery gives a key for `R` and one for `-R`,
and both satisfy `OP_CHECKSIG` — verification compares only the x-coordinate,
which they share. So each sighash yields two puzzle strings for one
multiplication: `Q0 = A - T` and `Q1 = -A - T`. Every rate in
`bench/bench_pinning.mojo` is per *candidate*; the puzzle-evaluation rate,
which is what 2^46.4 counts, is twice that.

**The CPU and GPU do different arithmetic on purpose.** The CPU multiplies
`r^-1 * z` as scalars and uses the generator comb; the GPU walks a comb built
over `B` and never multiplies two scalars at all. Two implementations sharing
an algorithm agree when both are wrong. This also means the kernel needs no
`mulmod` — the routine whose carry propagation the reference CUDA
implementation had to fix after it produced false positives.

**The midstate is what makes it affordable.** The QSB script is ~5 KB, so
hashing the whole sighash preimage per candidate would be ~80 SHA-256 blocks.
`SighashPlan` advances the state over the fixed prefix once and each candidate
absorbs only the ~96-byte tail: 2 blocks, plus 1 for the outer hash.

### Testing something that takes 2^46 work

Nothing in the test suite searches for a real solution. Four separate ideas:

1. **The predicate is cheap to invert.** There are exactly twelve valid DER
   shapes for 20 bytes, `(rlen, slen)` from `(1, 12)` to `(12, 1)`. So every
   accepting input is *constructed*, and rejecting ones are made by mutating
   one byte. Full coverage of both branches in milliseconds.
2. **Difficulty is a parameter.** `PuzzleMode.LEADING_ZEROS` runs the whole
   pipeline — sighash, recovery, RIPEMD-160 — against a predicate whose cost is
   a knob, so the search machinery gets exercised end to end in under a second.
3. **`PuzzleMode.DER_PARTIAL` is a genuine prefix of the real test.** The full
   2^-46.4 predicate decomposes into near-independent structural checks, and
   `der_partial(b, 7)` is `is_valid_der(b)` exactly. `test_der.mojo` proves the
   levels are monotonic on random input, so a level-4 solve pins down the same
   bytes a mainnet solve does, for 2^18 less work.
4. **Every step has an independent oracle.** `tests/vectors/pinning.txt` comes
   from the pure-Python reference in `gen_vectors.py`, and
   `examples/node/verify_pinning.js` re-checks a solve with bitcoinjs-lib and
   @noble/curves — a third implementation, in another language.

That last one has already earned its keep: the example's filler byte was 0xab,
which is `OP_CODESEPARATOR`. The legacy sighash strips it from the scriptCode,
so bitcoinjs disagreed with a scriptCode that Mojo and Python both hashed
verbatim. The filler is `0x51` now, and `sighash.mojo` documents that it hashes
the scriptCode as given.

### Measured

M5 Pro, `bench/bench_pinning.mojo`, 5 KB scriptCode:

| | candidates/s | puzzle evals/s |
|---|---:|---:|
| one CPU core | 117 k | 235 k |
| GPU | 1.03 M | 2.07 M |

8.9x, and a full 2^46.4 pinning solve would be ~540 days here against a
reported 4.7 days on one RTX PRO 6000. Real solves produced on this machine:
level 3 (2^-24) in 3.0 s, level 4 (2^-28.4) in 334 s, both verified by
`examples/node/verify_pinning.js`. Some of that gap is hardware and some
is the table: the reference uses 16 chunks of 65536 points (16 additions per
multiplication) where our comb uses 64 of 16.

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
- **A `var` parameter mutated in place miscompiles on Mojo 1.0.0 at -O1 and
  above.** `reduce_once` in `gpu_scalar.mojo` was written as
  `def f(var d: Limbs)` mutating `d` and returning `d^`. Under `TestSuite` the
  result came back corrupted — silently, no diagnostic. The discriminator that
  settles it: the same source compiled `-O0` passes and `-O1`, `-O2`, `-O3`
  fail, which correct code cannot do.

  `tools/mojo_optimizer_bug_repro.mojo` is a self-contained 90-line
  reproduction (only `std.testing`). All five ingredients are required: the
  `var` parameter, the `geq_order` guard around the mutation, the real
  subtraction, a byte round-trip on the input, and being called through
  `TestSuite`. Remove any one and it evaporates.

  **Already fixed upstream.** It reproduces on Mojo 1.0.0 (built 2026-08-09)
  and does *not* reproduce on 1.1.0.dev2026082905. Almost certainly
  modular/modular#6759, "TrivialRegisterPassable struct corrupted when passed
  by value across a function-call boundary", closed 2026-08-17 — between the
  two builds, with the same signature of silent by-value corruption across a
  call boundary. No new issue is needed.

  The workaround — borrow the parameter and mutate a local copy, which is what
  `add_mod_order` always did — is in place and costs nothing. It can be
  reverted once this project's toolchain moves past 1.0.0.
- **The GPU has its own version of that bug, and it is not fixed.** The
  NVIDIA/PTX backend miscompiles device code at `-O1` and above (the default is
  `-O3`), zeroing an `Array`/aggregate passed by value across a call boundary —
  the same family as the CPU `modular#6759`. On the RTX 3070 the 32-bit-limb
  field multiply (`_reduce512`) is wrong on the nightly at `-O3` (a regression;
  fine on stable `-O3`), and the SHA-256 sighash (`sighash_from_plan`) is
  wrong at `-O3` on **both** stable and nightly. The by-value `Array[UInt8, 192]`
  tail is *not* the trigger, despite the resemblance: removing that parameter
  keeps the bug, while making SHA-256's `compress` `@always_inline` removes it.
  `MOJO_ISSUE_gpu_sighash.md` has the measured matrix of what the trigger needs. Everything is correct at `-O0`, on the CPU, and on Metal — which
  is why it was never seen until the code first ran on CUDA. One report and one
  repro per instance: `MOJO_ISSUE_gpu_fieldmul.md` +
  `tools/mojo_gpu_fieldmul_bug_repro.mojo`, and `MOJO_ISSUE_gpu_sighash.md` +
  `tools/mojo_gpu_sighash_bug_repro.mojo`. Both repros are self-contained —
  `std` and `max.gpu.host` only, so `mojo run` needs no `-I` and neither one
  depends on this project or its submodules. The sighash one carries its own
  copy of the SHA-256 for that reason: a toy compression function in the same
  wrapper does not trigger the miscompile, so the hash cannot be stubbed out.
  Practical consequence: the GPU kernels only compute correctly on NVIDIA at
  `-O0`, where they are ~10,000x too slow to benchmark. See `NEXT.md`.
- **Package extension is `.mojoc` on nightly, `.mojopkg` on stable 1.0.0.** The
  nightly (mojo ≥ 1.1.0.dev) renamed the `mojo precompile` output; imports
  resolve by module name through `-I .deps` regardless, so only `build_deps.sh`
  cares. It writes `.mojoc` and clears any stale `.mojopkg`.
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

Of QSB, only phase one. A complete spend also needs:

* **the two digest rounds** — subset selection over ~150 dummy signatures,
  where `FindAndDelete` changes the scriptCode per candidate. That breaks the
  midstate optimisation completely, since the *fixed* part of the sighash is no
  longer fixed, so it needs a different inner loop rather than a parameter
  change to this one;
* **HORS one-time signatures** and the hash commitments they reveal;
* **a script generator** fitting ~150 signatures, ~150 commitments and two
  rounds of verification logic into 10,000 bytes and 201 non-push opcodes;
* **transaction assembly** and a consensus-level verifier.

None of that is GPU work, and all of it is a project in its own right.

**The backlog lives in `NEXT.md`**, in measured priority order, with the
benchmark that justifies each item and notes on how to do it. In short: widen
the comb to a 16-bit window (4.48x on 53% of the pinning kernel, measured, not
estimated), then batch the pair of field inversions, then parallelise the CPU
search so the speedup figures cannot be misread as "GPU versus this machine".

An earlier version of this section called the inversion the largest win left.
That was wrong: `bench_comb_width.mojo` measured the comb at 4.48x against
roughly 1.6x for the inversion, on a larger share of the budget.
