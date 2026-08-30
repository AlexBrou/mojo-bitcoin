# NVIDIA/PTX miscompiles a SHA-256d sighash at -O1+ (stable and nightly)

On the NVIDIA (PTX) GPU backend, a double SHA-256 (SHA-256d) over a preimage,
resumed from a precomputed midstate, produces the **wrong digest** at
optimization levels `-O1` and above (**the default is `-O3`**), and the correct
digest at `-O0`. There is no diagnostic. The CPU backend is correct. This
reproduces at `-O1`, `-O2` and `-O3` on **both** the current stable release and
the nightly, so it is long-standing (unlike a closely-related field-multiply
miscompile on the same backend, which is a nightly regression, filed
separately).

## Environment

* **Reproduces at `-O1`+:** Mojo `1.0.0` (`ed45d567`) / `max 26.5.0`
  **and** Mojo `1.1.0.dev2026083005` (`ffc874b9`) / `max 26.6.0.dev2026083005`
* NVIDIA GeForce RTX 3070, driver `595.71.05`, CUDA 13.2, Linux x86_64
* **Does NOT reproduce:** Apple M5 Pro / Metal, macOS, on *either* toolchain
  (`1.0.0` and `1.1.0.dev2026083005`) at every optimization level

## Behavior

| backend | -O0 | -O1 | -O2 | -O3 (default) |
|---|:--:|:--:|:--:|:--:|
| CPU | ok | ok | ok | ok |
| **NVIDIA/PTX, 1.0.0** | ok | **256/256 wrong** | **256/256 wrong** | **256/256 wrong** |
| **NVIDIA/PTX, 1.1.0.dev2026083005** | ok | **256/256 wrong** | **256/256 wrong** | **256/256 wrong** |
| Apple/Metal, 1.1.0.dev2026083005 | ok | ok | ok | ok |
| Apple/Metal, 1.0.0 | ok | ok | ok | ok |

**The bug is specific to the NVIDIA/PTX backend.** The Metal rows are the same
reproducer on an Apple M5 Pro — see "Backend scope" below.

## Reproducer

**One file, no dependencies.** It imports only `std` and `max.gpu.host`; the
SHA-256 is inlined in full (FIPS 180-4 — no intrinsics, no heap, no 128-bit
integers, register and stack only). No include path is needed:

```
mojo run -O0 repro.mojo    # mismatches: 0     OK
mojo run -O3 repro.mojo    # mismatches: 256   WRONG
```

The inlined hash is not incidental. The miscompile needs a *real* SHA-256 — a
toy compression function in the same wrapper does not reproduce it (see
"Isolation") — and it is sensitive to that hash's exact compiled structure, so a
differently-written SHA-256 may not trigger it either.

The wrapper around it is the standard sighash shape: resume from a midstate,
patch two little-endian fields into the by-value tail, hash, then hash the
digest again.

```mojo
comptime Bytes = Pointer[UInt8, MutAnyOrigin]
comptime TAIL = 192


def sighash(
    state: State,
    blocks: Int,
    tail: Array[UInt8, TAIL],
    tail_len: Int,
    seq_off: Int,
    lt_off: Int,
    sequence: UInt32,
    locktime: UInt32,
) -> UInt8:
    var buf = tail.copy()
    for i in range(4):
        buf[seq_off + i] = UInt8((sequence >> UInt32(8 * i)) & 0xFF)
        buf[lt_off + i] = UInt8((locktime >> UInt32(8 * i)) & 0xFF)
    var h = Sha256()
    h.s = state
    h.buf_len = 0
    h.total = UInt64(blocks * 64)
    h.write(Span(buf)[0:tail_len])
    var first = h.digest()
    var g = Sha256()
    g.write(first)
    return g.digest()[0]


def kmain(dst: Bytes, nn: Int64):
    var i = global_idx.x
    if Int64(i) >= nn:
        return
    var tail = Array[UInt8, TAIL](fill=0x51)
    dst[unsafe_offset = Int(i)] = sighash(
        mkstate(), 78, tail, 100, 40, 44, UInt32(Int(i)), UInt32(0)
    )
```

Each of the 256 threads writes one byte; `main` recomputes the same 256 values
on the host and counts the disagreements.

<details>
<summary><b>The complete file</b> — copy, save as <code>repro.mojo</code>, run</summary>

```mojo
"""Self-contained reproduction of a Mojo NVIDIA/PTX optimizer miscompilation.

Instance 2, companion to `mojo_gpu_fieldmul_bug_repro.mojo`: a Bitcoin-style
legacy sighash -- a double SHA-256 over a preimage, resumed from a precomputed
midstate, with the message tail passed by value -- computed on the GPU, one
thread per candidate, then compared to the same function run on the host. Every
one of the 256 results differs at -O3; all match at -O0.

    mojo run -O0 tools/mojo_gpu_sighash_bug_repro.mojo    # mismatches: 0    OK
    mojo run -O3 tools/mojo_gpu_sighash_bug_repro.mojo    # mismatches: 256  WRONG

Observed on NVIDIA RTX 3070 (driver 595.71.05, CUDA 13.2), Linux x86_64, at
-O1, -O2 and -O3 on both stable Mojo 1.0.0 and the 1.1.0.dev2026083005 nightly.
Correct on the CPU at every -O level, and correct on Apple/Metal at every -O
level. See MOJO_ISSUE_gpu_sighash.md.

The miscompile needs a *real* SHA-256 -- a toy compression function in the same
wrapper does not reproduce it -- so the hash is inlined below in full rather
than imported: FIPS 180-4, no intrinsics, no heap, nothing but registers and
stack. Only `std` is used.
"""

from std.bit import byte_swap
from std.gpu import global_idx
from std.memory import unsafe_memcpy

from max.gpu.host import DeviceContext


# ---------------------------------------------------------------------------
# SHA-256, FIPS 180-4. Portable: no intrinsics, runs on host and device alike.
# ---------------------------------------------------------------------------

comptime BLOCK_SIZE = 64
comptime DIGEST_SIZE = 32

comptime State = SIMD[DType.uint32, 8]
comptime Block = Array[UInt8, BLOCK_SIZE]
comptime Digest = Array[UInt8, DIGEST_SIZE]

# Section 4.2.2: the first 32 bits of the fractional parts of the cube roots of
# the first 64 primes.
comptime K: Array[UInt32, 64] = [
    0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5,
    0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
    0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3,
    0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
    0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC,
    0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
    0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7,
    0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
    0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13,
    0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
    0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3,
    0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070,
    0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5,
    0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
    0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208,
    0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2,
]


@always_inline
def initial_state() -> State:
    """Section 5.3.3: the fractional parts of the square roots of the first
    eight primes."""
    return State(
        0x6A09E667,
        0xBB67AE85,
        0x3C6EF372,
        0xA54FF53A,
        0x510E527F,
        0x9B05688C,
        0x1F83D9AB,
        0x5BE0CD19,
    )


@always_inline
def _rotr(x: UInt32, n: UInt32) -> UInt32:
    return (x >> n) | (x << (32 - n))


def compress(mut state: State, block: Block):
    """Absorb one 64-byte block into `state`.

    Fully unrolled with a 16-word rolling message schedule. `byte_swap` rather
    than `from_bytes[big_endian=True]`, which is ignored on some GPU targets.
    """
    var wv = byte_swap(SIMD[DType.uint32, 16].from_bytes(block))
    var w = Array[UInt32, 16](uninitialized=True)
    comptime for i in range(16):
        w[i] = wv[i]

    var a = state[0]
    var b = state[1]
    var c = state[2]
    var d = state[3]
    var e = state[4]
    var f = state[5]
    var g = state[6]
    var h = state[7]

    comptime for i in range(64):
        comptime j = i & 15
        comptime if i >= 16:
            comptime j1 = (j + 1) & 15
            comptime j9 = (j + 9) & 15
            comptime j14 = (j + 14) & 15
            var s0 = _rotr(w[j1], 7) ^ _rotr(w[j1], 18) ^ (w[j1] >> 3)
            var s1 = _rotr(w[j14], 17) ^ _rotr(w[j14], 19) ^ (w[j14] >> 10)
            w[j] = w[j] + s0 + w[j9] + s1

        comptime ki = K[i]
        var t1 = (
            h
            + (_rotr(e, 6) ^ _rotr(e, 11) ^ _rotr(e, 25))
            + ((e & f) ^ (~e & g))
            + ki
            + w[j]
        )
        var t2 = (_rotr(a, 2) ^ _rotr(a, 13) ^ _rotr(a, 22)) + (
            (a & b) ^ (a & c) ^ (b & c)
        )
        h = g
        g = f
        f = e
        e = d + t1
        d = c
        c = b
        b = a
        a = t1 + t2

    state[0] += a
    state[1] += b
    state[2] += c
    state[3] += d
    state[4] += e
    state[5] += f
    state[6] += g
    state[7] += h


struct Sha256(Copyable, Movable):
    """Streaming SHA-256. `s` / `buf_len` / `total` are public so a hasher can
    be resumed from a midstate, which is what the sighash below does."""

    var s: State
    var buf: Block
    var buf_len: Int
    var total: UInt64

    def __init__(out self):
        self.s = initial_state()
        self.buf = Block(uninitialized=True)
        self.buf_len = 0
        self.total = 0

    def write(mut self, data: Span[UInt8, _]):
        var n = len(data)
        self.total += UInt64(n)
        var i = 0

        if self.buf_len != 0:
            var take = BLOCK_SIZE - self.buf_len
            if take > n:
                take = n
            unsafe_memcpy(
                dest=Pointer(to=self.buf[self.buf_len]),
                src=data.unsafe_ptr(),
                count=take,
            )
            self.buf_len += take
            i = take
            if self.buf_len == BLOCK_SIZE:
                compress(self.s, self.buf)
                self.buf_len = 0

        while n - i >= BLOCK_SIZE:
            unsafe_memcpy(
                dest=Pointer(to=self.buf[0]),
                src=data.unsafe_ptr().unsafe_offset(i),
                count=BLOCK_SIZE,
            )
            compress(self.s, self.buf)
            i += BLOCK_SIZE

        var rest = n - i
        if rest != 0:
            unsafe_memcpy(
                dest=Pointer(to=self.buf[self.buf_len]),
                src=data.unsafe_ptr().unsafe_offset(i),
                count=rest,
            )
            self.buf_len += rest

    def _finish(mut self):
        """Section 5.1.1: append 0x80, pad with zeros, then the message length
        in bits as a big-endian 64-bit value."""
        var bits = self.total * 8
        self.buf[self.buf_len] = 0x80
        self.buf_len += 1

        if self.buf_len > 56:
            while self.buf_len < BLOCK_SIZE:
                self.buf[self.buf_len] = 0
                self.buf_len += 1
            compress(self.s, self.buf)
            self.buf_len = 0

        while self.buf_len < 56:
            self.buf[self.buf_len] = 0
            self.buf_len += 1
        for i in range(8):
            self.buf[56 + i] = UInt8((bits >> UInt64(56 - 8 * i)) & 0xFF)
        compress(self.s, self.buf)
        self.buf_len = 0

    def digest(mut self) -> Digest:
        self._finish()
        var out = Digest(uninitialized=True)
        Pointer(to=out[0]).unsafe_bitcast[UInt32]().unsafe_store[width=8](
            0, byte_swap(self.s)
        )
        return out^


# ---------------------------------------------------------------------------
# The wrapper the miscompile needs: SHA-256d from a midstate, tail by value.
# ---------------------------------------------------------------------------

comptime Bytes = Pointer[UInt8, MutAnyOrigin]
comptime TAIL = 192


def sighash(
    state: State,
    blocks: Int,
    tail: Array[UInt8, TAIL],
    tail_len: Int,
    seq_off: Int,
    lt_off: Int,
    sequence: UInt32,
    locktime: UInt32,
) -> UInt8:
    """A legacy Bitcoin sighash: SHA-256d over the preimage, resumed from a
    precomputed midstate, tail passed by value. `sequence` / `locktime` are
    patched into the tail before hashing."""
    var buf = tail.copy()
    for i in range(4):
        buf[seq_off + i] = UInt8((sequence >> UInt32(8 * i)) & 0xFF)
        buf[lt_off + i] = UInt8((locktime >> UInt32(8 * i)) & 0xFF)
    var h = Sha256()
    h.s = state
    h.buf_len = 0
    h.total = UInt64(blocks * 64)
    h.write(Span(buf)[0:tail_len])
    var first = h.digest()
    var g = Sha256()
    g.write(first)
    return g.digest()[0]


def mkstate() -> State:
    """A stand-in midstate. Any eight words do; these are not a real one."""
    var st = State(0)
    for j in range(8):
        st[j] = UInt32(0x6A09E667 + j * 0x11111111)
    return st


def kmain(dst: Bytes, nn: Int64):
    var i = global_idx.x
    if Int64(i) >= nn:
        return
    var tail = Array[UInt8, TAIL](fill=0x51)
    dst[unsafe_offset = Int(i)] = sighash(
        mkstate(), 78, tail, 100, 40, 44, UInt32(Int(i)), UInt32(0)
    )


def main() raises:
    var dev = DeviceContext()
    print("device:", dev.name())
    var nn = 256
    var d = dev.enqueue_create_buffer[DType.uint8](nn)
    dev.enqueue_function[kmain](
        d.unsafe_ptr(), Int64(nn), grid_dim=(nn + 31) // 32, block_dim=32
    )
    var hb = dev.enqueue_create_host_buffer[DType.uint8](nn)
    dev.enqueue_copy(dst_buf=hb, src_buf=d)
    dev.synchronize()
    var mism = 0
    for i in range(nn):
        var tail = Array[UInt8, TAIL](fill=0x51)
        var want = sighash(
            mkstate(), 78, tail, 100, 40, 44, UInt32(i), UInt32(0)
        )
        if hb[i] != want:
            mism += 1
    print("candidates:", nn)
    print("mismatches:", mism)
    if mism != 0:
        print("MISCOMPILED (rebuild at -O0)")
    else:
        print("OK")
```

</details>

## Backend scope

The reproducer above does **not** miscompile on the Apple/Metal backend, at any
optimization level, on either toolchain. Checked on an Apple M5 Pro:

* this reproducer, `-O0` / `-O1` / `-O2` / `-O3`, on `1.1.0.dev2026083005` and
  on `1.0.0`. (Those runs predate the inlining: they used the earlier form of
  this file, which imported the same SHA-256 rather than carrying a copy of it.
  The hash and the wrapper are otherwise identical, and the inlined version is
  the one measured in the NVIDIA rows above, at all four levels on both
  toolchains.) The 256 device results are non-trivial and varied — 160 distinct
  byte values — and every one matches the host, so this is a real agreement and
  not a kernel that silently failed to launch;
* the project this was found in, whose GPU kernel computes exactly this
  sighash — SHA-256d resumed from a midstate, tail passed by value — around a
  million times per launch. Its results are cross-checked against a CPU
  implementation and, for one solved instance, against bitcoinjs-lib and
  @noble/curves. 14 GPU tests, all passing at the default `-O3` on Metal.

A negative on a second backend is weaker evidence than a positive: this
reproducer is explicitly sensitive to the hash's exact compiled structure (see
"Isolation"), so Metal declining to trip on it does not prove Metal's pipeline
is free of the same class of bug. But it does place this instance in the PTX
backend rather than in a target-independent pass — which, given the same
signature appears in the field-multiply issue on the same backend and in
modular#6759 on the CPU, is the useful thing to know.

## Isolation

The bug is sensitive to the *combination* — no single ingredient triggers it.
Each of the following is **correct** at `-O3` on the GPU:

| variant | -O3 |
|---|:--:|
| plain SHA-256 of a local buffer | ok |
| SHA-256 of a buffer passed as an `Array[192]` by value | ok |
| SHA-256 resumed from a hand-set midstate, local buffer | ok |
| a hand-written toy hash in the full sighash shape | ok |
| **real SHA-256 in the full sighash shape (above)** | **wrong** |

## Narrowing it down

Every row below is the reproducer with one change, run at `-O3` on the RTX 3070.
"ok" means all 256 device results match the host; "wrong" means all 256 differ.

**Required for the miscompile:**

| change | -O3 | what it rules in |
|---|:--:|---|
| unchanged | wrong | — |
| `@always_inline` on `compress` | **ok** | the out-of-line call to `compress` is needed |
| drop the second hash, return the first digest | **ok** | the second SHA-256 is needed |
| `write()`'s trailing `unsafe_memcpy` → element-wise loop | **ok** | that one raw-pointer copy is needed |
| ... same copy, source made a local buffer | **ok** | either side of it is enough |
| ... same copy, destination written element-wise | **ok** | likewise |
| read the second hasher's `buf` after `write()` | **ok** | *any* observation of it removes the bug |
| pre-fill the second hasher's `buf` before `write()` | **ok** | likewise |
| return both digests (64 bytes/thread) instead of one | **ok** | likewise |

**Not required — these stay wrong at `-O3`:**

| change | -O3 | what it rules out |
|---|:--:|---|
| `@always_inline` on `sighash` | wrong | not `sighash`'s call boundary |
| no `Array[192]` parameter at all (tail built inside) | wrong | **not the by-value aggregate parameter** |
| start from the standard IV, no midstate | wrong | not the midstate resume |
| `digest()`'s pointer store → byte-wise loop | wrong | not that raw-pointer store |
| `compress` takes the block by reference (`mut`) | wrong | not the by-value block parameter |
| state as `Array[UInt32, 8]` instead of `SIMD` | wrong | not the register-passable vector |
| whole-block `unsafe_memcpy` → element-wise loop | wrong | not that copy, only the trailing one |

Other properties of the wrong output:

* **deterministic** — byte-identical across runs, and identical at `block_dim`
  1, 32, 64 and 256, so it is not a race, not shared-memory reuse and not
  uninitialized-memory-dependent;
* **thread-dependent** — 167 distinct values across 256 threads, so it is not a
  zeroed aggregate (which is how the related field-multiply miscompile on this
  backend presents);
* **not a coherent hash of a wrong input** — the device output matches none of
  the obvious candidates: zeroed tail, unpatched tail, `total` carried over,
  state carried over from the first hasher, second hash over the tail, digest
  without the byte swap. Each scores at chance (0–2 of 256).

## What the PTX shows

`mojo build --emit asm -O3` (the `.ptx` sidecar), against the same at `-O0`:

* at `-O3` all of the kernel's stack objects are merged into one
  `__local_depot1[480]`, and `compress` stays an **out-of-line call** taking the
  64-byte block and the 32-byte state by value in `.param` space, returning the
  new state in `retval0[32]` — three call sites, matching the three
  compressions;
* `unsafe_memcpy` is lowered to a byte-at-a-time local-memory copy loop;
* as far as this could be traced by hand, the kernel-side addressing is
  self-consistent: the copies, the `0x80` pad byte, the zero fill and the
  length field all land at the offsets the source calls for, and the block each
  `compress` reads is the block just assembled.

So the wrong value could not be localized inside the emitted code, and it
cannot be localized by experiment either: **every attempt to observe an
intermediate makes the miscompile disappear** (see the table above). What is
established is which constructs the trigger needs — an out-of-line call taking
an aggregate by value, fed from a stack buffer written through a raw pointer —
and that removing any one of them fixes it.

## Where in the compiler

Read against the now-open compiler source (`modular/modular`, Apache-2.0), with
the pass timing report from `mojo build --emit asm -O3 --mlir-timing
--mlir-timing-display=list`:

* **`-O0` vs `-O1` is a specific pass set.** In
  `KGEN/lib/Compiler/Pipeline/Pipeline.cpp`, the nested pipeline the inliner
  runs returns immediately when `optimizationLevel < 1`; at `>= 1` it adds
  SimplifyCF, SROA, Mem2Reg, Canonicalizer, CSE, HoistTrivialInvariants and
  StackReuse. That is the whole of what `-O0` buys here.
* **`StackReuse` is not it.** It elides stack allocations that provably hold the
  same value as another live one, which would fit the symptom well — but it does
  not appear in the `-O3` pass timing report for this compilation. What does
  run: `AutomaticInline`, `InlineParametric`, `ApplyInliner`, `Mem2Reg`, `SROA`,
  `CSEPass`, `Canonicalizer`, `SCCP`.
* **The device target uses 32-bit local pointers.** The offload line reads
  `nvptx64-nvidia-cuda sm_86 [target-abi=shortptr]`, and the device module's
  datalayout is `...-p5:32:32-...` — allocas are addrspace(5) with 32-bit
  pointers, which is why the `-O3` PTX addresses one `__local_depot1[480]`
  through a 32-bit `%SPL`. This is target-specific in the right way to explain
  a fault the CPU and Metal do not see. `--target-abi` does not override it
  (the flag applies to the host module; the offload target stays `shortptr`).
* **The NVPTX backend is stock upstream LLVM.** `MODULE.bazel` pins
  `llvm-project` at `a033a30d0e9f54da1001efbf276113fe36401c41` and none of the
  patches in `bazel/public-patches/` touch NVPTX. So if the fault is in
  codegen rather than in a KGEN pass, it should be reachable with an
  unpatched `opt`/`llc`.
* **The handoff artifact exists.** `mojo build --emit llvm` writes a device
  module sidecar, `*.nvptx.ll` (~200 KB for this reproducer), next to the host
  IR. That is the input to try under stock `opt -O3` + `llc -march=nvptx64
  -mcpu=sm_86` at the pinned commit.

What could not be done from outside: the release driver compiles the pass
options out (`MODULAR_PRODUCTION` turns each `DEFINE_CL_OPTION` into a plain
field), so there is no way to disable an individual pass and bisect the
pipeline without building the compiler from source.

## Related

A field-multiply miscompile on the same backend (filed separately) and the CPU
issue modular#6759 ("TrivialRegisterPassable struct corrupted when passed by
value across a function-call boundary") share the outward signature: silent
corruption at `-O1+`, no diagnostic, correct at `-O0` and on the CPU.
modular#6759 was fixed for the CPU; the GPU backend still shows this family,
and this instance affects the current stable release.

The narrowing above stops short of proving it is the *same* defect, and one
detail argues against a straight by-value-parameter story: removing the
by-value `Array[192]` parameter does not fix this one, while making `compress`
inline does. What the two GPU instances do share is that both need an
out-of-line call at `-O1+` and both vanish under `-O0`.

## Workaround

Build the GPU code at `-O0`. For this reproducer `@always_inline` on
`compress` also restores the correct result at `-O3`, but that is a
perturbation of a fragile trigger, not a fix — nothing here shows the same
combination cannot arise elsewhere in the same compilation.
