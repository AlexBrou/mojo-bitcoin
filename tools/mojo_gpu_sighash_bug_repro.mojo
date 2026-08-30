"""NVIDIA/PTX -O1+ miscompilation, instance 2: a SHA-256d sighash.

Companion to `mojo_gpu_fieldmul_bug_repro.mojo`. This one imports a SHA-256
implementation and computes a Bitcoin-style legacy sighash on the GPU -- a
double SHA-256 over a preimage, resumed from a precomputed midstate, with the
message tail passed by value -- then compares each result to the host. Every
one differs at -O3; all match at -O0.

The wrapper below is a faithful reimplementation of the standard sighash shape;
the miscompile needs a *real* SHA-256 (a toy compression function does not
reproduce it), so this file depends on one via import rather than inlining it.

To run, clone a SHA-256 library that exposes `Sha256[backend]` with settable
`.s` / `.buf_len` / `.total`, `.write(Span)` and `.digest()`, and a
`constants.State`, and put its `src` on the include path:

    mojo run -O0 -I <sha256>/src tools/mojo_gpu_sighash_bug_repro.mojo   # mismatches: 0    OK
    mojo run -O3 -I <sha256>/src tools/mojo_gpu_sighash_bug_repro.mojo   # mismatches: 256  WRONG

Observed on NVIDIA RTX 3070 (driver 595.71.05, CUDA 13.2), Linux x86_64, at -O3
on both stable Mojo 1.0.0 and the 1.1.0.dev2026083005 nightly. See
MOJO_ISSUE_gpu_sighash.md.
"""

from max.gpu.host import DeviceContext
from std.gpu import global_idx

from sha256 import Sha256, Backend
from sha256.constants import State as Sha256State

comptime Bytes = Pointer[UInt8, MutAnyOrigin]
comptime TAIL = 192


# A legacy Bitcoin sighash: SHA-256d over the preimage, resumed from a
# precomputed midstate, tail passed by value. `sequence`/`locktime` are patched
# into the tail before hashing.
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
