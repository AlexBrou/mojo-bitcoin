"""QSB pinning: GPU against CPU, and what that means at full difficulty.

Run with:  ./tools/mojo.sh run bench/bench_pinning.mojo

Both sides count hits over the same range, and the benchmark refuses to print a
timing until the counts agree -- a rate from a kernel that quietly did less
work would be worse than no number at all.

The rates are measured against an easy predicate so the counts are non-trivial,
but the work per candidate is identical to the real search: the predicate is
twenty bytes of structural tests at the very end of a sighash, a comb
multiplication, two point additions, two inversions and two RIPEMD-160 blocks.
Swapping it for the real DER test changes nothing measurable.
"""

from std.time import perf_counter_ns

from bitcoin.der import PuzzleMode
from bitcoin.pinning import PinningPuzzle, count_hits_cpu
from bitcoin.pinning_gpu import GpuPinning, count_hits_gpu
from bitcoin.sighash import (
    SighashPlan,
    TxTemplate,
    encode_varint,
    put_u64_le,
)
from secp256k1.api import Secp256k1

# 2^46.4, the probability that twenty random bytes parse as DER.
comptime DER_WORK = 9.66e13


def rate(n: Int, ns: Int) -> Float64:
    return Float64(n) / (Float64(ns) / 1e9)


def dec(v: Float64, places: Int) -> String:
    var scale = 1
    for _ in range(places):
        scale *= 10
    var scaled = Int(v * Float64(scale) + 0.5)
    var whole = scaled // scale
    var frac = scaled - whole * scale
    var fs = String(frac)
    while fs.byte_length() < places:
        fs = "0" + fs
    return String(whole) + "." + fs


def fmt_rate(r: Float64) -> String:
    if r >= 1e6:
        return dec(r / 1e6, 2) + " M/s"
    return dec(r / 1e3, 1) + " k/s"


def pad(s: String, width: Int) -> String:
    var out = String(s)
    while out.byte_length() < width:
        out += " "
    return out^


def human_time(seconds: Float64) -> String:
    if seconds < 90.0:
        return dec(seconds, 1) + " s"
    if seconds < 5400.0:
        return dec(seconds / 60.0, 1) + " min"
    if seconds < 172800.0:
        return dec(seconds / 3600.0, 1) + " hours"
    if seconds < 63072000.0:
        return dec(seconds / 86400.0, 1) + " days"
    return dec(seconds / 31557600.0, 1) + " years"


def main() raises:
    print("QSB transaction pinning: GPU vs CPU")
    print("===================================")
    print()

    var ctx = Secp256k1()
    var sk = List[UInt8](length=32, fill=0)
    sk[31] = 0x2A
    var msg = List[UInt8](length=32, fill=0x11)
    var puz = PinningPuzzle(ctx, ctx.sign(msg, sk)[0])

    # A 5 KB scriptCode, the size QSB's bare script actually reaches.
    var sc = List[UInt8](length=5000, fill=0xAB)
    var outs = List[UInt8]()
    encode_varint(1, outs)
    put_u64_le(50000, outs)
    encode_varint(22, outs)
    for _ in range(22):
        outs.append(0x51)
    var txid = List[UInt8](length=32, fill=0x33)
    var plan = SighashPlan(TxTemplate(2, txid^, 0, sc^, outs^))

    var t0 = perf_counter_ns()
    var gpu = GpuPinning(ctx, puz)
    var t1 = perf_counter_ns()

    print("device      :", gpu.device_name())
    print(
        "scriptCode  :",
        5000,
        "bytes ->",
        plan.blocks,
        "SHA-256 blocks precomputed,",
    )
    print("              ", plan.tail_len, "bytes of tail per candidate")
    print(
        "setup       :",
        dec(Float64(t1 - t0) / 1e6, 0) + " ms",
        "(comb table over B, upload, self-test)",
    )
    print()

    print("throughput, in (sequence, locktime) candidates per second.")
    print("Each candidate tests TWO puzzle strings, one per recovered key,")
    print("so the puzzle-evaluation rate is twice the figure below.")
    print()
    print("   batch    CPU (1 core)    GPU             speedup    hits")
    print("  ---------------------------------------------------------")

    var best_gpu = 0.0
    var best_cpu = 0.0
    for n in materialize[[16384, 65536, 262144, 1048576]]():
        var a0 = perf_counter_ns()
        var chits = count_hits_cpu(
            ctx, puz, plan, PuzzleMode.LEADING_ZEROS, 12, 0, n
        )
        var a1 = perf_counter_ns()

        var b0 = perf_counter_ns()
        var ghits = count_hits_gpu(
            gpu, plan, PuzzleMode.LEADING_ZEROS, 12, 0, n
        )
        var b1 = perf_counter_ns()

        if chits != ghits:
            raise Error(
                "CPU and GPU disagree at n="
                + String(n)
                + ": "
                + String(chits)
                + " vs "
                + String(ghits)
                + " -- the timings would be meaningless"
            )

        var crate = rate(n, a1 - a0)
        var grate = rate(n, b1 - b0)
        best_cpu = crate
        best_gpu = grate
        print(
            "  "
            + pad(String(n), 9)
            + pad(fmt_rate(crate), 16)
            + pad(fmt_rate(grate), 16)
            + pad(dec(grate / crate, 1) + "x", 11)
            + String(chits)
        )
    print()

    # 2^46.4 counts puzzle *evaluations*, and each candidate supplies two.
    print("puzzle evaluations per second")
    print("   one CPU core :", fmt_rate(best_cpu * 2.0))
    print("   this GPU     :", fmt_rate(best_gpu * 2.0))
    print()
    print("expected wall clock for one 2^46.4 pinning solve")
    print()
    print("   one CPU core        ", human_time(DER_WORK / (best_cpu * 2.0)))
    print("   this GPU            ", human_time(DER_WORK / (best_gpu * 2.0)))
    print(
        "   RTX PRO 6000        ",
        human_time(DER_WORK / 238e6),
        "(238 M/s, reported)",
    )
    print(
        "   8 of those          ",
        human_time(DER_WORK / (8.0 * 238e6)),
        "(reported: a real hit in ~6 hours)",
    )
    print()
    print("   The reference figure is quoted as published; whether it counts")
    print("   candidates or evaluations is not stated, so treat the last two")
    print("   rows as the reference's own numbers rather than a like-for-like")
    print("   comparison.")
    print()
    print("   Pinning is one of three phases of roughly equal cost, so a full")
    print("   QSB spend is about three times any of these.")
