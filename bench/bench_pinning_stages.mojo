"""Where does the pinning kernel's time go?

Run with:  ./tools/mojo.sh run bench/bench_pinning_stages.mojo

One kernel with a runtime `stage` cutoff read from the params buffer. The value
is uniform across threads, so there is no divergence, and each stage measures
the cumulative cost of everything up to it. Every stage folds its *entire*
result into the output byte — an earlier version consumed only the first byte
of the sighash and the compiler duly deleted most of the work.

Measured on an M5 Pro, 1,048,576 candidates, 5 KB scriptCode, best of five:

    stage                                cumulative    added   share
    1  sighash only (2-3 SHA-256 blocks)   0.005 us   0.005    ~0.5%
    2  + z*B comb multiplication           0.495 us   0.490    ~53%
    3  + 1st point add and inversion       0.705 us   0.210    ~23%
    4  + 2nd point add and inversion       0.911 us   0.206    ~22%
    5  + 2x RIPEMD-160 and predicate       0.915 us   ~0.02    ~2%

Stages 1 and 5 are quoted loosely on purpose: both are around or below the
run-to-run spread of a single launch, so the honest statement is that the
sighash and the hashing together cost a couple of percent, not that they cost
some particular number of nanoseconds. Stage 5's increment sometimes measures
slightly negative, which is why `dec` is sign-safe.

Two things to take from that. The midstate trick works: the sighash, which
would have been ~80 SHA-256 blocks without it, is now half a percent of the
budget. And the elliptic curve is everything else — 53% in the comb
multiplication, 45% in the two inversions.

So the two optimizations worth having, in order:

(The reference CUDA implementation cannot be run here — it is CUDA-only and
this is a Mac — so nothing below is a like-for-like measurement against it.
The comparison rests on its published 238 M/s figure.)

* **A wider comb.** `mul_gen` walks 64 blocks of 16 entries, one point
  addition per block. The CUDA reference uses 16 chunks of 65536, so 16
  additions instead of 64 — 4x fewer, at the cost of a 64 MB table instead of
  64 KB. That alone would take stage 2 from 0.49 us to roughly 0.12 us.
* **Batching the two inversions.** Each candidate inverts twice, once per
  recovered key. One Montgomery inversion over the pair costs one inversion
  plus three multiplications, which would fold most of one of those 0.21 us
  steps away.
"""

from max.gpu.host import DeviceBuffer, DeviceContext
from std.gpu import global_idx
from std.time import perf_counter_ns

from sha256 import Backend
from sha256.constants import State as Sha256State

from secp256k1.api import Secp256k1
from secp256k1.gpu32 import FeGpu, GeGpu, GEN_TABLE_WORDS, ScalarBits, mul_gen

from bitcoin.der import PuzzleMode, matches
from bitcoin.gpu_scalar import from_be_bytes, reduce_once
from bitcoin.pinning import PinningPuzzle, serialize_comb_table
from bitcoin.pinning_gpu import (
    PARAMS_LEN,
    P_AX,
    P_AY,
    P_BASE_LT,
    P_BITS,
    P_BLOCKS,
    P_LT_OFF,
    P_MODE,
    P_SEQ_OFF,
    P_STATE,
    P_TAIL,
    P_TAIL_LEN,
    GpuPinning,
    _fe_at,
    _puzzle_hash_gpu,
    _u16_le,
    _u32_le,
)
from bitcoin.sighash import (
    SighashPlan,
    TAIL_CAP,
    TxTemplate,
    encode_varint,
    put_u64_le,
    sighash_from_plan,
)

comptime Bytes = Pointer[UInt8, MutAnyOrigin]
comptime Words = Pointer[UInt32, MutAnyOrigin]
comptime P_STAGE = 240  # unused byte in the params block


def kernel_stage(
    table: Words, params: Bytes, flags: Bytes, start: Int64, n: Int64
):
    var i = global_idx.x
    if Int64(i) >= n:
        return
    var stage = Int(params[unsafe_offset=P_STAGE])

    var blocks = Int(_u32_le(params, P_BLOCKS))
    var tail_len = _u16_le(params, P_TAIL_LEN)
    var seq_off = _u16_le(params, P_SEQ_OFF)
    var lt_off = _u16_le(params, P_LT_OFF)
    var base_lt = _u32_le(params, P_BASE_LT)

    var state = Sha256State(0)
    for j in range(8):
        var off = P_STATE + j * 4
        state[j] = (
            (UInt32(params[unsafe_offset=off]) << 24)
            | (UInt32(params[unsafe_offset=off + 1]) << 16)
            | (UInt32(params[unsafe_offset=off + 2]) << 8)
            | UInt32(params[unsafe_offset=off + 3])
        )
    var tail = Array[UInt8, TAIL_CAP](fill=0)
    for j in range(tail_len):
        tail[j] = params[unsafe_offset=P_TAIL + j]

    var c = start + Int64(i)
    var sequence = UInt32(c & 0xFFFFFFFF)
    var locktime = base_lt + UInt32((c >> 32) & 0xFFFFFFFF)

    var z = sighash_from_plan(
        state, blocks, tail, tail_len, seq_off, lt_off, sequence, locktime
    )
    # Fold every byte in, so no stage can be partly dead-code eliminated.
    var out: UInt8 = 0
    for j in range(32):
        out ^= z[j]

    if stage >= 2:
        var t = mul_gen(table, ScalarBits(reduce_once(from_be_bytes(z))))
        for j in range(8):
            out ^= UInt8(t.x.n[j] & 0xFF) ^ UInt8(t.z.n[j] & 0xFF)
        if stage >= 3:
            var neg_t = t.neg()
            var a = GeGpu(_fe_at(params, P_AX), _fe_at(params, P_AY), False)
            var q0 = neg_t.add_ge(a).to_ge()
            for j in range(8):
                out ^= UInt8(q0.x.n[j] & 0xFF) ^ UInt8(q0.y.n[j] & 0xFF)
            if stage >= 4:
                var q1 = neg_t.add_ge(a.neg()).to_ge()
                for j in range(8):
                    out ^= UInt8(q1.x.n[j] & 0xFF) ^ UInt8(q1.y.n[j] & 0xFF)
                if stage >= 5:
                    var h0 = _puzzle_hash_gpu(q0)
                    var h1 = _puzzle_hash_gpu(q1)
                    for j in range(20):
                        out ^= h0[j] ^ h1[j]
                    if matches(h0, PuzzleMode.LEADING_ZEROS, 12):
                        out ^= 0x40
                    if matches(h1, PuzzleMode.LEADING_ZEROS, 12):
                        out ^= 0x80
    flags[unsafe_offset=i] = out


def dec(v: Float64, places: Int) -> String:
    """Fixed-point, sign-safe. The naive version printed -0.008 as "-1.993"."""
    var neg = v < 0.0
    var a = -v if neg else v
    var scale = 1
    for _ in range(places):
        scale *= 10
    var scaled = Int(a * Float64(scale) + 0.5)
    var frac = String(scaled % scale)
    while frac.byte_length() < places:
        frac = "0" + frac
    var out = String("-") if neg else String("")
    return out + String(scaled // scale) + "." + frac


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

    var sc = List[UInt8](length=5000, fill=0x51)
    var outs = List[UInt8]()
    encode_varint(1, outs)
    put_u64_le(50000, outs)
    encode_varint(22, outs)
    for _ in range(22):
        outs.append(0x51)
    var txid = List[UInt8](length=32, fill=0x33)
    var plan = SighashPlan(TxTemplate(2, txid^, 0, sc^, outs^))

    var gpu = GpuPinning(ctx, puz)
    var dev = DeviceContext()
    print("device:", dev.name())
    print()

    var words = serialize_comb_table(puz.b_table)
    var htab = dev.enqueue_create_host_buffer[DType.uint32](GEN_TABLE_WORDS)
    dev.synchronize()
    for i in range(GEN_TABLE_WORDS):
        htab[i] = words[i]
    var dtab = dev.enqueue_create_buffer[DType.uint32](GEN_TABLE_WORDS)
    dev.enqueue_copy(dst_buf=dtab, src_buf=htab)
    dev.synchronize()

    var base = gpu._params(plan, PuzzleMode.LEADING_ZEROS, 12, 0)
    var n = 1 << 20
    var block_size = 32

    print("  stage                                   cumulative     added")
    print("  ------------------------------------------------------------")
    var names = [
        "1  sighash only (2-3 SHA-256 blocks)",
        "2  + z*B comb multiplication",
        "3  + 1st point add and inversion",
        "4  + 2nd point add and inversion",
        "5  + 2x RIPEMD-160 and predicate",
    ]
    var prev = 0.0
    for st in range(1, 6):
        var p = base.copy()
        p[P_STAGE] = UInt8(st)
        var hp = dev.enqueue_create_host_buffer[DType.uint8](PARAMS_LEN)
        dev.synchronize()
        for i in range(PARAMS_LEN):
            hp[i] = p[i]
        var dp = dev.enqueue_create_buffer[DType.uint8](PARAMS_LEN)
        dev.enqueue_copy(dst_buf=dp, src_buf=hp)
        var df = dev.enqueue_create_buffer[DType.uint8](n)

        # warm up, then time
        for rep in range(2):
            if rep == 1:
                dev.synchronize()
            var t0 = perf_counter_ns()
            dev.enqueue_function[kernel_stage](
                dtab.unsafe_ptr(),
                dp.unsafe_ptr(),
                df.unsafe_ptr(),
                Int64(0),
                Int64(n),
                grid_dim=(n + block_size - 1) // block_size,
                block_dim=block_size,
            )
            dev.synchronize()
            var t1 = perf_counter_ns()
            if rep == 1:
                var secs = Float64(t1 - t0) / 1e9
                var us = secs * 1e6 / Float64(n)
                print(
                    "  "
                    + pad(names[st - 1], 39)
                    + pad(dec(us, 3) + " us", 15)
                    + dec(us - prev, 3)
                    + " us"
                )
                prev = us
