# NVIDIA/PTX miscompiles a SHA-256d sighash at -O1+ (stable and nightly)

On the NVIDIA (PTX) GPU backend, a double SHA-256 (SHA-256d) over a preimage,
resumed from a precomputed midstate, produces the **wrong digest** at
optimization levels `-O1` and above (**the default is `-O3`**), and the correct
digest at `-O0`. There is no diagnostic. The CPU backend is correct. This
reproduces at `-O3` on **both** the current stable release and the nightly, so
it is long-standing (unlike a closely-related field-multiply miscompile on the
same backend, which is a nightly regression, filed separately).

## Environment

* **Reproduces at `-O3`:** Mojo `1.0.0` (`ed45d567`) / `max 26.5.0`
  **and** Mojo `1.1.0.dev2026083005` (`ffc874b9`) / `max 26.6.0.dev2026083005`
* NVIDIA GeForce RTX 3070, driver `595.71.05`, CUDA 13.2, Linux x86_64
* **Does NOT reproduce:** Apple M5 Pro / Metal, macOS, on *either* toolchain
  (`1.0.0` and `1.1.0.dev2026083005`) at every optimization level

## Behavior

| backend | -O0 | -O1 | -O2 | -O3 (default) |
|---|:--:|:--:|:--:|:--:|
| CPU | ok | ok | ok | ok |
| **NVIDIA/PTX, 1.0.0** | ok | n/m | n/m | **256/256 wrong** |
| **NVIDIA/PTX, 1.1.0.dev2026083005** | ok | n/m | n/m | **256/256 wrong** |
| Apple/Metal, 1.1.0.dev2026083005 | ok | ok | ok | ok |
| Apple/Metal, 1.0.0 | ok | n/m | n/m | ok |

**The bug is specific to the NVIDIA/PTX backend.** The Metal rows are the same
reproducer, unmodified, on an Apple M5 Pro — see "Backend scope" below.

## Reproducer

**Requires a SHA-256 library on the include path — clone the repo below.** The
miscompile needs a real SHA-256; a toy compression function does not reproduce
it (see "Isolation"), and because the bug is sensitive to the hash's exact
compiled structure a *different* SHA-256 may not trigger it either. The
reproducer therefore imports the specific implementation it was found with:

> Clone: `<SHA-256 library repo URL>` — it exposes `Sha256[backend]` with
> public, settable `.s` / `.buf_len` / `.total`, `.write(Span[UInt8, _])`,
> `.digest()`, and a `constants.State` (eight `UInt32`). Put its `src` on the
> include path.

```
mojo run -O0 -I <sha256>/src repro.mojo    # mismatches: 0     OK
mojo run -O3 -I <sha256>/src repro.mojo    # mismatches: 256   WRONG
```

```
mojo run -O0 -I <sha256>/src repro.mojo    # mismatches: 0     OK
mojo run -O3 -I <sha256>/src repro.mojo    # mismatches: 256   WRONG
```

The wrapper is a faithful implementation of the standard sighash shape (resume
from a midstate, patch two little-endian fields into the by-value tail, hash,
then hash the digest again):

```mojo
from max.gpu.host import DeviceContext
from std.gpu import global_idx

from sha256 import Sha256, Backend
from sha256.constants import State as Sha256State

comptime Bytes = Pointer[UInt8, MutAnyOrigin]
comptime TAIL = 192


def sighash(
    state: Sha256State,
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
    var h = Sha256[Backend.PORTABLE]()
    h.s = state
    h.buf_len = 0
    h.total = UInt64(blocks * 64)
    h.write(Span(buf)[0:tail_len])
    var first = h.digest()
    var g = Sha256[Backend.PORTABLE]()
    g.write(first)
    return g.digest()[0]


def mkstate() -> Sha256State:
    var st = Sha256State(0)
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

## Backend scope

The reproducer above does **not** miscompile on the Apple/Metal backend, at any
optimization level, on either toolchain. Checked on an Apple M5 Pro:

* this file's reproducer verbatim, `-O0` / `-O1` / `-O2` / `-O3`, on
  `1.1.0.dev2026083005` and on `1.0.0`, against the same SHA-256 library. The
  256 device results are non-trivial and varied — 160 distinct byte values —
  and every one matches the host, so this is a real agreement and not a kernel
  that silently failed to launch;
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

So the miscompile depends on the real SHA-256's `write`/`compress`/`digest`
structure interacting with the surrounding double-hash-from-midstate wrapper —
not on any one construct in isolation. Everything is register/stack only: no
heap, no 128-bit integers, no intrinsics.

## Related

This has the same signature as a field-multiply miscompile on the same backend
(filed separately) and as the CPU issue modular#6759
("TrivialRegisterPassable struct corrupted when passed by value across a
function-call boundary"): an aggregate silently corrupted across a call at
`-O1+`, no diagnostic, correct at `-O0` and on the CPU. modular#6759 was fixed
for the CPU; the GPU backend still exhibits it, and this instance affects the
current stable release.

## Workaround

Build the GPU code at `-O0`.
