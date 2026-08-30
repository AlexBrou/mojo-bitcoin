"""How much would a wider comb actually buy, on real hardware?

Run with:  ./tools/mojo.sh run bench/bench_comb_width.mojo

`gpu32.mul_gen` walks 64 blocks of a 4-bit window: 64 point additions per
scalar multiplication, from a 64 KB table. The CUDA reference behind the QSB
paper uses 16 chunks of a 16-bit window -- 16 additions, from a 64 MB table.
Fewer additions, but every lookup is a data-dependent read into a working set
far too large to cache, so operation counts alone cannot settle the trade.

Measured on an M5 Pro, 1,048,576 scalar multiplications, best of three:

    window  adds  table      us/mult   vs 4-bit
    4       64    0.06 MB    0.5532    1.00x
    8       32    0.50 MB    0.2422    2.28x
    12      22    5.50 MB    0.2004    2.76x
    16      16    64.00 MB   0.1234    4.48x

So the wide table wins outright, and by slightly more than the 4x its addition
count predicts. On unified memory the 64 MB working set costs nothing
measurable; on a discrete GPU it would have to be re-checked.

Adopting a 16-bit window would take the pinning kernel from 0.93 us per
candidate to about 0.55 us. Batching the pair of field inversions through one
Montgomery inversion would take it to roughly 0.35 us -- together about 2.7x.

The kernel here takes the window width as a runtime argument, so one launch
configuration serves every row. That costs a little speed relative to a
comptime width, equally in every row.
"""

from max.gpu.host import DeviceBuffer, DeviceContext
from std.gpu import global_idx
from std.time import perf_counter_ns

from secp256k1.api import Secp256k1
from secp256k1.group import Ge, Gej, set_all_gej_var
from secp256k1.gpu32 import FeGpu, GeGpu, GejGpu, ScalarBits
from secp256k1.scalar import Scalar

from bitcoin.pinning import PinningPuzzle, serialize_comb_table

comptime Words = Pointer[UInt32, MutAnyOrigin]


def build_table(base: Ge, window: Int, blocks: Int) raises -> List[Ge]:
    """`table[b * 2^w + j] == j * (2^w)^b * base`, as load_ge expects."""
    var entries = 1 << window
    var jac = List[Gej](capacity=blocks * entries)
    var b = Gej.from_ge(base)
    for _ in range(blocks):
        var acc = Gej.infinity_point()
        for _ in range(entries):
            jac.append(acc)
            acc = acc.add_var(b)
        for _ in range(window):
            b = b.double()
    return set_all_gej_var(jac)


def kernel_mul(
    table: Words,
    scalars: Words,
    outp: Words,
    window: Int64,
    blocks: Int64,
    n: Int64,
):
    """One scalar multiplication per thread, window width chosen at runtime."""
    var i = global_idx.x
    if Int64(i) >= n:
        return
    var w = Int(window)
    var nb = Int(blocks)
    var entries = 1 << w

    var d = Array[UInt32, 8](fill=0)
    for j in range(8):
        d[j] = scalars[unsafe_offset=Int(i) * 8 + j]
    var k = ScalarBits(d^)

    var acc = GejGpu.infinity_point()
    for b in range(nb):
        var digit = Int(k.bits(b * w, w))
        if digit != 0:
            var base = (b * entries + digit) * 16
            var x = Array[UInt32, 8](fill=0)
            var y = Array[UInt32, 8](fill=0)
            for j in range(8):
                x[j] = table[unsafe_offset=base + j]
                y[j] = table[unsafe_offset=base + 8 + j]
            acc = acc.add_ge(GeGpu(FeGpu(x^), FeGpu(y^), False))
    # Consume the whole result so nothing can be elided.
    var acc32: UInt32 = 0
    for j in range(8):
        acc32 ^= acc.x.n[j] ^ acc.y.n[j] ^ acc.z.n[j]
    outp[unsafe_offset=i] = acc32


def dec(v: Float64, p: Int) -> String:
    var sc = 1
    for _ in range(p):
        sc *= 10
    var s = Int(v * Float64(sc) + 0.5)
    var f = String(s % sc)
    while f.byte_length() < p:
        f = "0" + f
    return String(s // sc) + "." + f


def pad(s: String, w: Int) -> String:
    var o = String(s)
    while o.byte_length() < w:
        o += " "
    return o^


def main() raises:
    var ctx = Secp256k1()
    var sk = List[UInt8](length=32, fill=0)
    sk[31] = 0x2A
    var msg = List[UInt8](length=32, fill=0x11)
    var puz = PinningPuzzle(ctx, ctx.sign(msg, sk)[0])

    var dev = DeviceContext()
    print("device:", dev.name())
    print()

    var n = 1 << 20
    var block_size = 32

    # Random-ish scalars, uploaded once.
    var sw = List[UInt32](capacity=n * 8)
    var seed: UInt32 = 12345
    for _ in range(n * 8):
        seed = seed * 1664525 + 1013904223
        sw.append(seed)
    var hs = dev.enqueue_create_host_buffer[DType.uint32](n * 8)
    dev.synchronize()
    for i in range(n * 8):
        hs[i] = sw[i]
    var ds = dev.enqueue_create_buffer[DType.uint32](n * 8)
    dev.enqueue_copy(dst_buf=ds, src_buf=hs)
    var dout = dev.enqueue_create_buffer[DType.uint32](n)
    dev.synchronize()

    print("  window  blocks  adds  table size   us/mult   vs 4-bit")
    print("  ------------------------------------------------------")
    var baseline = 0.0

    for w in materialize[[4, 8, 12, 16]]():
        var blocks = (256 + w - 1) // w
        var entries = 1 << w
        var words = blocks * entries * 16

        var t0 = perf_counter_ns()
        var table = build_table(puz.b_point, w, blocks)
        var flat = serialize_comb_table(table)
        var t1 = perf_counter_ns()

        var ht = dev.enqueue_create_host_buffer[DType.uint32](words)
        dev.synchronize()
        for i in range(words):
            ht[i] = flat[i]
        var dt = dev.enqueue_create_buffer[DType.uint32](words)
        dev.enqueue_copy(dst_buf=dt, src_buf=ht)
        dev.synchronize()

        var best = 1.0e18
        for rep in range(4):
            dev.synchronize()
            var a0 = perf_counter_ns()
            dev.enqueue_function[kernel_mul](
                dt.unsafe_ptr(),
                ds.unsafe_ptr(),
                dout.unsafe_ptr(),
                Int64(w),
                Int64(blocks),
                Int64(n),
                grid_dim=(n + block_size - 1) // block_size,
                block_dim=block_size,
            )
            dev.synchronize()
            var a1 = perf_counter_ns()
            if rep == 0:
                continue
            var us = Float64(a1 - a0) / 1e3 / Float64(n)
            if us < best:
                best = us
        if w == 4:
            baseline = best
        var mb = Float64(words * 4) / 1048576.0
        print(
            "  "
            + pad(String(w), 8)
            + pad(String(blocks), 8)
            + pad(String(blocks), 6)
            + pad(dec(mb, 2) + " MB", 13)
            + pad(dec(best, 4), 10)
            + dec(baseline / best, 2)
            + "x"
        )
        print(
            "        (host table build:", dec(Float64(t1 - t0) / 1e9, 1), "s )"
        )
