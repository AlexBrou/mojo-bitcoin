# Where to pick this up

State as of **2026-08-30**. CLAUDE.md is the durable reference for how things
work; this file is what a session needs to know to carry on, and should be
rewritten rather than appended to as things land.

Everything below was measured on an **Apple M5 Pro**, Mojo **1.0.0 stable**.

## NVIDIA / CUDA port (2026-08-30) — blocked by a Mojo GPU compiler bug

Run on an **RTX 3070** (Linux, driver 595.71.05, CUDA 13.2) for the first time;
everything else here was Metal-only. Two results:

**The Mojo GPU code is CUDA-portable with zero source changes.** Same kernels,
same GPU-safe subset (written for Metal), correct arithmetic on CUDA. The only
non-source changes: pixi channel → `max-nightly`, and `.mojopkg` → `.mojoc` (the
nightly renamed the precompiled-package extension; `tools/build_deps.sh`
updated). At **`-O0` the whole pinning pipeline is correct** on the RTX 3070 —
the self-test passes and CPU/GPU hit counts agree.

**But both current Mojo compilers miscompile the GPU code at the default `-O3`.**
A PTX-backend optimizer bug: correct at `-O0`, correct on the CPU, correct on
Metal at `-O3`. Two independent, reproduced instances, one report each:

| stage | mechanism | nightly -O3 | stable -O3 | any -O0 | report |
|---|---|:--:|:--:|:--:|---|
| field multiply | `_reduce512`, `Array[16]` | wrong | ok | ok | [fieldmul](MOJO_ISSUE_gpu_fieldmul.md) |
| SHA-256 sighash | `sighash_from_plan`, `Array[192]` tail by value | wrong | wrong | ok | [sighash](MOJO_ISSUE_gpu_sighash.md) |

The field-multiply break is a **nightly regression**; the sighash break is
**long-standing** (stable too). Both zero an aggregate passed **by value across a
call boundary** — the GPU cousin of the CPU `modular#6759` this project already
documents for the CPU. Repros:
[`tools/mojo_gpu_fieldmul_bug_repro.mojo`](tools/mojo_gpu_fieldmul_bug_repro.mojo)
(self-contained) and
[`tools/mojo_gpu_sighash_bug_repro.mojo`](tools/mojo_gpu_sighash_bug_repro.mojo).

**Benchmark: blocked.** `-O3` is miscompiled; `-O0` is correct but the
unoptimized kernel runs at ~100 candidates/s — *slower* than the `-O0` CPU
(4.8 k/s) and ~10,000× under the reference's full-opt CUDA (RTX 4070 SUPER
88 M/s). No meaningful GPU-vs-CUDA number is possible until the compiler is
fixed. Ways forward: wait for the fix, or work around each miscompiled call site
in source — plausible on **stable**, where only the sighash breaks at `-O3`
(pass the tail by pointer / drop the by-value `Array` param), though it may be
whack-a-mole if other stages break too.

Why Metal never saw it: its backend lacks the bug, and these kernels had never
been built for NVIDIA — the Metal self-tests pass at `-O3`, so nothing flagged
it until the first CUDA run.

## What works

| | |
|---|---|
| Wallet | BIP-39 seed phrases from `getentropy(2)`, BIP-32 derivation, P2PKH / P2SH-P2WPKH / P2WPKH, WIF, mainnet and testnet |
| Vanity search | CPU and GPU. 113 k/s per core, 1.37 M/s GPU, **12.2x** |
| QSB pinning | CPU and GPU. 117 k/s per core, 1.03 M/s GPU, **8.9x**. Real solves at level 3 (3.0 s) and level 4 (334 s) |
| Cross-checks | 115 tests; every layer against an independent oracle; a pinning solve re-verified by bitcoinjs-lib and @noble/curves |

Three commits on `main`, pushed: `2d8125e` (wallet + vanity), `f857582` (QSB
pinning), `ed567a0` (comb-width measurement and the reference comparison).

## Where the time goes

`bench/bench_pinning_stages.mojo`, per candidate, 5 KB scriptCode:

| stage | added | share |
|---|---:|---:|
| sighash (2-3 SHA-256 blocks, thanks to the midstate) | ~0.005 us | ~0.5% |
| **z\*B comb multiplication** | **0.490 us** | **~53%** |
| two point additions and inversions | 0.416 us | ~45% |
| two RIPEMD-160 and the predicate | ~0.020 us | ~2% |

The elliptic curve is essentially the whole budget. Hashing is noise.

## Backlog, in measured priority order

### 1. Widen the comb to a 16-bit window — 4.48x on 53% of the kernel

**This is the biggest win and it is already measured**, not estimated.
`bench/bench_comb_width.mojo` times the real trade on real hardware:

| window | adds | table | us/mult | vs ours |
|---:|---:|---:|---:|---:|
| 4 (today) | 64 | 0.06 MB | 0.5532 | 1.00x |
| 8 | 32 | 0.50 MB | 0.2422 | 2.28x |
| 12 | 22 | 5.50 MB | 0.2004 | 2.76x |
| 16 | 16 | 64.00 MB | 0.1234 | **4.48x** |

Better than the 4x its addition count predicts; on unified memory the 64 MB
working set costs nothing measurable. **Re-check on a discrete GPU** before
assuming it holds there.

How: `gpu32.mul_gen` hardcodes `GEN_WINDOW = 4` / `GEN_ENTRIES = 16` /
`GEN_BLOCKS = 64` in the dependency, so this needs our own multiply rather than
a parameter change. `bench_comb_width.mojo` already has a working one that
takes the width at runtime — lift it into `pinning_gpu.mojo`, and generalise
`pinning.build_comb_table` (it is already parameterised by window and blocks in
the benchmark). Watch the upload: 64 MB through
`enqueue_create_host_buffer` one word at a time is slow, and the table build is
~0.3 s on the host.

Payoff: 0.93 us -> ~0.55 us per candidate, about **1.7x**.

### 2. Batch the pair of field inversions — ~1.6x on the remaining 45%

Each candidate inverts twice, once per recovered key. One Montgomery inversion
over the pair costs one inversion plus three multiplications instead of two
inversions.

How: `GejGpu.to_ge()` does its own `_fe_inv`, so this needs a `to_ge_pair(a, b)`
written against `FeGpu` — `i = (z0*z1)^-1`, then `z0inv = i*z1`, `z1inv = i*z0`,
and the usual `x/z^2, y/z^3` for each.

Payoff, on top of item 1: ~0.55 us -> ~0.35 us, so **~2.7x** overall against
today. That would make this implementation roughly 1.9x *ahead* of the CUDA
reference in field multiplications per puzzle evaluation — see the accounting
in CLAUDE.md.

### 3. Multi-core CPU search

Both speedup figures (12.2x vanity, 8.9x pinning) are against **one core**.
That is stated everywhere it appears, but a reader will hear "GPU versus this
machine". Parallelising the CPU search across cores would make the comparison
one people cannot misread.

### 4. Resumable searches

A level-5 solve is ~12 hours. Right now a run that is interrupted starts from
index zero. The search is already a pure function of the candidate index, so
this is bookkeeping: persist `(start, examined)` and reload it.

### 5. Revert the optimizer workaround, once off Mojo 1.0.0

`gpu_scalar.reduce_once` takes its argument borrowed and copies, to dodge a
1.0.0 miscompilation (see CLAUDE.md and `tools/mojo_optimizer_bug_repro.mojo`).
Fixed upstream; the workaround costs nothing, so this is tidiness only.

## Not started, and each a project

The rest of QSB: the two **digest rounds** (subset selection over ~150 dummy
signatures, with `FindAndDelete` changing the scriptCode per candidate — which
breaks the midstate optimisation entirely and needs a different inner loop),
**HORS** one-time signatures, a **script generator** inside 10,000 bytes and 201
non-push opcodes, and **transaction assembly**. None of it is GPU work.

## Environment, for a clean start

* **Stable compiler on purpose.** `pixi.toml` uses `conda.modular.com/max`,
  which resolves to Mojo 1.0.0. Nothing here needs a nightly.
* **GPU work needs the Metal Toolchain**, which is a separate Xcode component:
  `xcodebuild -downloadComponent MetalToolchain`. Without it every kernel fails
  with "Metal Compiler failed to compile metallib" and the error points at the
  `DeviceContext` import, which is misleading. Check `xcrun metal --version`
  first.
* **First run after a clone**: `git submodule update --init --recursive`, then
  `./tools/build_deps.sh`. `tools/mojo.sh` does the latter automatically.
* `BITCOIN_SKIP_GPU=1 ./run_tests.sh` on a machine without a device.
* **Long GPU runs**: use `caffeinate -i`. A sleep mid-run cost one level-4
  attempt.
* `TestSuite` prints **milliseconds**. `Summary [ 2071 ]` is 2 seconds.

## Open questions

* **Does the reference's 238 M/s count candidates or puzzle evaluations?** Its
  README does not say, and the answer changes the comparison by 2x. If they
  check both recovered keys as we do, our optimized form would be level with
  them per evaluation rather than ~1.9x ahead.
* **Does the 16-bit comb still win on a discrete GPU?** The 64 MB table is
  free on unified memory; over PCIe with a real cache hierarchy it may not be.
* **How efficient is our kernel really?** Our field arithmetic runs at an
  estimated low single-digit percent of device peak. That estimate rests on an
  ALU count for the M5 Pro that is not verified. A pure integer-throughput
  micro-benchmark would turn it into a measurement, and would tell us whether
  items 1 and 2 are the ceiling or just the start.

## Related, outside this repo

* `../MOJO_ISSUE_memchr_truncation.md` — the `String.find` phantom-match bug
  (single-byte needles past 65536 bytes). Filed upstream by Alex. The
  workaround here is the 60000-byte cap in `tools/gen_vectors.py`, plus
  `test_wordlist_stays_under_the_split_bug_threshold`.
* `tools/mojo_memchr_bug_repro.mojo` and `tools/mojo_optimizer_bug_repro.mojo`
  reproduce the two Mojo bugs this project hit.
