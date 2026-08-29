"""The pinning kernel against the CPU path.

The two are not the same algorithm. The CPU multiplies `r^-1 * z` as scalars
and walks the generator comb; the GPU walks a comb built over `B = r^-1 G` and
performs no modular multiplication at all. Agreement between them is therefore
evidence about the arithmetic, not just about the transcription -- and it is
exactly the check that catches the class of carry bug the reference CUDA
implementation had to fix.

Skipped when there is no GPU: set BITCOIN_SKIP_GPU=1.
"""

from std.testing import assert_equal, assert_true, TestSuite

from bitcoin.der import PuzzleMode
from bitcoin.pinning import (
    PinningPuzzle,
    count_hits_cpu,
    derive_keys,
    puzzle_hash,
    search_cpu,
)
from bitcoin.pinning_gpu import GpuPinning, count_hits_gpu
from bitcoin.sighash import (
    SighashPlan,
    TxTemplate,
    encode_varint,
    put_u64_le,
    sighash_of,
)
from secp256k1.api import Secp256k1
from secp256k1.util import bytes_to_hex


def _puzzle(ctx: Secp256k1) raises -> PinningPuzzle:
    var sk = List[UInt8](length=32, fill=0)
    sk[31] = 0x2A
    var msg = List[UInt8](length=32, fill=0x11)
    return PinningPuzzle(ctx, ctx.sign(msg, sk)[0])


def _plan(script_len: Int = 5000) raises -> SighashPlan:
    var sc = List[UInt8](length=script_len, fill=0xAB)
    var outs = List[UInt8]()
    encode_varint(1, outs)
    put_u64_le(50000, outs)
    encode_varint(22, outs)
    for _ in range(22):
        outs.append(0x51)
    var txid = List[UInt8](length=32, fill=0x33)
    return SighashPlan(TxTemplate(2, txid^, 0, sc^, outs^))


def test_device_is_present() raises:
    var ctx = Secp256k1()
    var gpu = GpuPinning(ctx, _puzzle(ctx))
    print("        device:", gpu.device_name())


def test_hit_counts_agree() raises:
    """The same range must yield the same number of hits on both.

    Several difficulties, so the comparison is not resting on a single rate.
    """
    var ctx = Secp256k1()
    var puz = _puzzle(ctx)
    var plan = _plan()
    var gpu = GpuPinning(ctx, puz)

    for bits in materialize[[4, 8, 12]]():
        var n = 20000
        var g = count_hits_gpu(gpu, plan, PuzzleMode.LEADING_ZEROS, bits, 0, n)
        var c = count_hits_cpu(
            ctx, puz, plan, PuzzleMode.LEADING_ZEROS, bits, 0, n
        )
        assert_equal(g, c)
        assert_true(c > 0)


def test_agrees_across_script_lengths() raises:
    """Block-boundary cases in the midstate, checked on the device too."""
    var ctx = Secp256k1()
    var puz = _puzzle(ctx)
    var gpu = GpuPinning(ctx, puz)

    for script_len in materialize[[0, 63, 64, 65, 127, 1000]]():
        var plan = _plan(script_len)
        var n = 4000
        var g = count_hits_gpu(gpu, plan, PuzzleMode.LEADING_ZEROS, 8, 0, n)
        var c = count_hits_cpu(
            ctx, puz, plan, PuzzleMode.LEADING_ZEROS, 8, 0, n
        )
        assert_equal(g, c)


def test_found_hits_are_real() raises:
    """Every hit the GPU reports must survive re-derivation on the CPU."""
    var ctx = Secp256k1()
    var puz = _puzzle(ctx)
    var plan = _plan()
    var gpu = GpuPinning(ctx, puz)

    var hits = gpu.search(
        ctx, puz, plan, PuzzleMode.LEADING_ZEROS, 16, 0, 400000, 0, 1
    )
    assert_true(len(hits) >= 1)
    var h = hits[0].copy()

    var z = sighash_of(plan, h.sequence, h.locktime)
    assert_equal(bytes_to_hex(z), bytes_to_hex(h.sighash))
    var qs = derive_keys(ctx.gen, puz, z)
    var q = qs[0] if h.recid == 0 else qs[1]
    assert_equal(bytes_to_hex(q.serialize33()), bytes_to_hex(h.pubkey))
    assert_equal(bytes_to_hex(puzzle_hash(q)), bytes_to_hex(h.puzzle_sig))


def test_first_hit_is_the_same_on_both() raises:
    """Not just the count -- the same candidate, in the same order."""
    var ctx = Secp256k1()
    var puz = _puzzle(ctx)
    var plan = _plan()
    var gpu = GpuPinning(ctx, puz)

    var c = search_cpu(
        ctx, puz, plan, PuzzleMode.LEADING_ZEROS, 14, 0, 200000, 0, 1
    )
    var g = gpu.search(
        ctx, puz, plan, PuzzleMode.LEADING_ZEROS, 14, 0, 200000, 0, 1
    )
    assert_true(len(c) >= 1)
    assert_equal(len(g), len(c))
    assert_equal(g[0].sequence, c[0].sequence)
    assert_equal(g[0].locktime, c[0].locktime)
    assert_equal(g[0].recid, c[0].recid)
    assert_equal(bytes_to_hex(g[0].pubkey), bytes_to_hex(c[0].pubkey))


def test_chunking_and_offsets() raises:
    """A range split across launches must equal one launch over the whole."""
    var ctx = Secp256k1()
    var puz = _puzzle(ctx)
    var plan = _plan()
    var gpu = GpuPinning(ctx, puz)

    var whole = count_hits_gpu(gpu, plan, PuzzleMode.LEADING_ZEROS, 8, 0, 12000)
    gpu.chunk = 997  # deliberately not a multiple of the block size
    var split = count_hits_gpu(gpu, plan, PuzzleMode.LEADING_ZEROS, 8, 0, 12000)
    assert_equal(split, whole)
    gpu.chunk = 1 << 20

    var lo = count_hits_gpu(gpu, plan, PuzzleMode.LEADING_ZEROS, 8, 0, 5000)
    var hi = count_hits_gpu(gpu, plan, PuzzleMode.LEADING_ZEROS, 8, 5000, 7000)
    assert_equal(lo + hi, whole)


def test_locktime_rollover() raises:
    """Candidates past 2^32 must advance locktime, on both paths."""
    var ctx = Secp256k1()
    var puz = _puzzle(ctx)
    var plan = _plan()
    var gpu = GpuPinning(ctx, puz)

    var start = UInt64(0xFFFFFFFF) - 500
    var n = 2000
    var g = count_hits_gpu(gpu, plan, PuzzleMode.LEADING_ZEROS, 6, start, n, 77)
    var c = count_hits_cpu(
        ctx, puz, plan, PuzzleMode.LEADING_ZEROS, 6, start, n, 77
    )
    assert_equal(g, c)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
