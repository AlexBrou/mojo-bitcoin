"""QSB pinning, against vectors from the independent Python reference.

Three things get checked separately, because they fail in different ways:

* the legacy sighash, including the midstate shortcut, at every script length
  that straddles a SHA-256 block boundary;
* public key recovery from a fixed `(r, s)`, for both parities;
* the puzzle hash, which is a bare RIPEMD-160 and *not* HASH160.

Then the search itself, at a difficulty low enough to actually find something.
"""

from std.testing import assert_equal, assert_raises, assert_true, TestSuite

from bitcoin.der import PuzzleMode, is_valid_der, matches
from bitcoin.pinning import (
    PinningPuzzle,
    build_comb_table,
    candidate_at,
    count_hits_cpu,
    derive_keys,
    puzzle_hash,
    search_cpu,
)
from bitcoin.ripemd160 import ripemd160
from bitcoin.sighash import (
    SighashPlan,
    TxTemplate,
    encode_varint,
    put_u64_le,
    sighash_of,
    sighash_reference,
)
from secp256k1.api import Secp256k1
from secp256k1.ecdsa import Signature
from secp256k1.scalar import Scalar
from secp256k1.util import bytes_to_hex, hex_to_bytes
from tests.vec import rows_for


def _tmpl_from(r: List[String]) raises -> TxTemplate:
    return TxTemplate(
        UInt32(Int(r[0])),
        hex_to_bytes(r[1]),
        UInt32(Int(r[2])),
        hex_to_bytes(r[3]),
        hex_to_bytes(r[4]),
    )


def test_sighash_reference() raises:
    """The straightforward whole-preimage hash, against Python."""
    for row in rows_for("pinning.txt", "SIGHASH"):
        var t = _tmpl_from(row.args)
        var seq = UInt32(Int(row.arg(5)))
        var lt = UInt32(Int(row.arg(6)))
        assert_equal(bytes_to_hex(sighash_reference(t, seq, lt)), row.arg(7))


def test_sighash_midstate_matches() raises:
    """The fast path must be bit-identical to the slow one.

    The midstate resumes SHA-256 on a block boundary and carries the remainder
    with the tail; an off-by-one there yields a plausible but wrong sighash,
    which would send the whole search after the wrong public keys.
    """
    for row in rows_for("pinning.txt", "SIGHASH"):
        var t = _tmpl_from(row.args)
        var plan = SighashPlan(t)
        var seq = UInt32(Int(row.arg(5)))
        var lt = UInt32(Int(row.arg(6)))
        assert_equal(bytes_to_hex(sighash_of(plan, seq, lt)), row.arg(7))


def test_sighash_varies_with_both_fields() raises:
    """Changing sequence or locktime must change the sighash.

    If either field failed to reach the hash, the search would grind over
    identical candidates forever and never explain why.
    """
    var row = rows_for("pinning.txt", "SIGHASH")[0].copy()
    var t = _tmpl_from(row.args)
    var plan = SighashPlan(t)
    var base = bytes_to_hex(sighash_of(plan, 7, 11))
    assert_true(bytes_to_hex(sighash_of(plan, 8, 11)) != base)
    assert_true(bytes_to_hex(sighash_of(plan, 7, 12)) != base)


def test_recover_both_parities() raises:
    """Both keys recoverable from one (r, s, z), from the Python reference."""
    var ctx = Secp256k1()
    for row in rows_for("pinning.txt", "RECOVER"):
        var r = Scalar.from_bytes(hex_to_bytes(row.arg(0)))[0]
        var s = Scalar.from_bytes(hex_to_bytes(row.arg(1)))[0]
        var puz = PinningPuzzle(ctx, Signature(r, s))

        var z = Array[UInt8, 32](fill=0)
        var zb = hex_to_bytes(row.arg(2))
        for i in range(32):
            z[i] = zb[i]

        var qs = derive_keys(ctx.gen, puz, z)
        assert_equal(bytes_to_hex(qs[0].serialize33()), row.arg(3))
        assert_equal(bytes_to_hex(qs[1].serialize33()), row.arg(4))


def test_puzzle_hash_is_plain_ripemd160() raises:
    """OP_RIPEMD160 is one hash. HASH160 would be the wrong puzzle."""
    for row in rows_for("pinning.txt", "PUZZLE"):
        var pub = hex_to_bytes(row.arg(0))
        assert_equal(bytes_to_hex(ripemd160(pub)), row.arg(1))


def test_comb_table_reproduces_the_base() raises:
    """`build_comb_table` must lay out j * 16^b * base, as `mul_gen` expects.

    Entry (0, 1) is the base itself and entry (1, 1) is 16 times it; getting
    the stride wrong would silently put the GPU on a different curve point for
    every candidate.
    """
    var ctx = Secp256k1()
    var base = ctx.gen.mult(Scalar.from_int(7)).to_ge_var()
    var table = build_comb_table(base)
    assert_equal(len(table), 64 * 16)

    assert_true(table[0].infinity)  # j == 0
    assert_true(table[1].eq_var(base))
    var sixteen = ctx.gen.mult(Scalar.from_int(7 * 16)).to_ge_var()
    assert_true(table[16 + 1].eq_var(sixteen))
    var three_times = ctx.gen.mult(Scalar.from_int(7 * 3)).to_ge_var()
    assert_true(table[3].eq_var(three_times))


def test_bad_signature_is_rejected() raises:
    """Not every r is the x-coordinate of a curve point."""
    var ctx = Secp256k1()
    with assert_raises():
        _ = PinningPuzzle(ctx, Signature(Scalar.zero(), Scalar.from_int(5)))
    with assert_raises():
        _ = PinningPuzzle(ctx, Signature(Scalar.from_int(5), Scalar.zero()))


def _puzzle(ctx: Secp256k1) raises -> PinningPuzzle:
    var sk = List[UInt8](length=32, fill=0)
    sk[31] = 0x2A
    var msg = List[UInt8](length=32, fill=0x11)
    return PinningPuzzle(ctx, ctx.sign(msg, sk)[0])


def _plan() raises -> SighashPlan:
    var sc = List[UInt8](length=5000, fill=0xAB)
    var outs = List[UInt8]()
    encode_varint(1, outs)
    put_u64_le(50000, outs)
    encode_varint(22, outs)
    for _ in range(22):
        outs.append(0x51)
    var txid = List[UInt8](length=32, fill=0x33)
    return SighashPlan(TxTemplate(2, txid^, 0, sc^, outs^))


def test_search_finds_a_reduced_difficulty_hit() raises:
    """The real predicate is 2^-46.4, so the search runs against an easy one.

    The pipeline under test is identical either way -- sighash, recovery,
    RIPEMD-160, predicate. Only the final test differs, which is what makes a
    2^46 proof of work have a fast test suite.
    """
    var ctx = Secp256k1()
    var puz = _puzzle(ctx)
    var plan = _plan()

    var hits = search_cpu(
        ctx, puz, plan, PuzzleMode.LEADING_ZEROS, 16, 0, 400000, 0, 1
    )
    assert_true(len(hits) >= 1)
    var h = hits[0].copy()

    # The reported hit must actually satisfy the predicate when recomputed
    # from scratch, not merely have been flagged.
    var z = sighash_of(plan, h.sequence, h.locktime)
    assert_equal(bytes_to_hex(z), bytes_to_hex(h.sighash))
    var qs = derive_keys(ctx.gen, puz, z)
    var q = qs[0] if h.recid == 0 else qs[1]
    assert_equal(bytes_to_hex(q.serialize33()), bytes_to_hex(h.pubkey))
    var hash20 = puzzle_hash(q)
    assert_equal(bytes_to_hex(hash20), bytes_to_hex(h.puzzle_sig))
    assert_true(matches(hash20, PuzzleMode.LEADING_ZEROS, 16))


def test_search_is_deterministic_and_range_respecting() raises:
    var ctx = Secp256k1()
    var puz = _puzzle(ctx)
    var plan = _plan()

    var a = count_hits_cpu(
        ctx, puz, plan, PuzzleMode.LEADING_ZEROS, 10, 0, 20000
    )
    var b = count_hits_cpu(
        ctx, puz, plan, PuzzleMode.LEADING_ZEROS, 10, 0, 20000
    )
    assert_equal(a, b)
    assert_true(a > 0)

    # A range split in two must total the same as the whole.
    var lo = count_hits_cpu(
        ctx, puz, plan, PuzzleMode.LEADING_ZEROS, 10, 0, 8000
    )
    var hi = count_hits_cpu(
        ctx, puz, plan, PuzzleMode.LEADING_ZEROS, 10, 8000, 12000
    )
    assert_equal(lo + hi, a)


def test_candidate_enumeration() raises:
    """The 64-bit candidate index maps onto (sequence, locktime)."""
    var c0 = candidate_at(0, 0, 100)
    assert_equal(c0[0], UInt32(0))
    assert_equal(c0[1], UInt32(100))

    var c1 = candidate_at(0xFFFFFFFF, 0, 100)
    assert_equal(c1[0], UInt32(0xFFFFFFFF))
    assert_equal(c1[1], UInt32(100))

    # Rolling past 2^32 advances locktime.
    var c2 = candidate_at(0xFFFFFFFF, 1, 100)
    assert_equal(c2[0], UInt32(0))
    assert_equal(c2[1], UInt32(101))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
