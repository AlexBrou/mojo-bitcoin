"""The hash-to-signature predicate.

A 2^-46.4 event never occurs by chance in a test, so nothing here searches for
one. Instead it uses the property that makes the predicate tractable: it is
cheap to *invert*. There are exactly twelve valid shapes, so every accepting
input can be constructed directly, and every rejecting input can be made by
mutating one byte of an accepting one.

That gives full coverage of both sides of the branch in milliseconds, and it is
what lets a 2^46 proof of work have a fast test suite.
"""

from std.testing import assert_equal, assert_false, assert_true, TestSuite

from bitcoin.der import (
    Candidate,
    der_partial,
    INT_TOTAL,
    PUZZLE_LEN,
    PuzzleMode,
    der_shape,
    is_valid_der,
    matches,
)
from bitcoin.rng import random_bytes


def build(rlen: Int, slen: Int, fill: UInt8 = 0x42) -> Candidate:
    """A valid 20-byte DER signature of the given shape."""
    var b = Candidate(fill=0)
    b[0] = 0x30
    b[1] = UInt8(PUZZLE_LEN - 3)
    b[2] = 0x02
    b[3] = UInt8(rlen)
    for i in range(rlen):
        b[4 + i] = fill  # 0x42 has its top bit clear and is not zero
    b[4 + rlen] = 0x02
    b[5 + rlen] = UInt8(slen)
    for i in range(slen):
        b[6 + rlen + i] = fill
    b[PUZZLE_LEN - 1] = 0x01  # sighash byte, unconstrained
    return b^


def test_all_twelve_shapes_are_accepted() raises:
    """(1,12) through (12,1) — the complete set."""
    var n = 0
    for rlen in range(1, INT_TOTAL):
        var slen = INT_TOTAL - rlen
        var b = build(rlen, slen)
        assert_true(is_valid_der(b))
        var shape = der_shape(b)
        assert_equal(shape[0], rlen)
        assert_equal(shape[1], slen)
        n += 1
    assert_equal(n, 12)


def test_wrong_length_split_is_rejected() raises:
    """`rlen + slen` must be exactly 13."""
    for rlen in range(1, INT_TOTAL):
        for slen in range(1, INT_TOTAL):
            if slen == INT_TOTAL - rlen:
                continue
            if 6 + rlen + slen >= PUZZLE_LEN:
                continue
            var b = build(rlen, INT_TOTAL - rlen)
            b[5 + rlen] = UInt8(slen)  # claim a different s length
            assert_false(is_valid_der(b))


def test_each_fixed_byte_matters() raises:
    """Mutating any structural byte must reject.

    The three tag bytes and the two length bytes are the whole reason the
    probability is 2^-46 rather than 1.
    """
    for rlen in range(1, INT_TOTAL):
        var slen = INT_TOTAL - rlen
        var good = build(rlen, slen)
        assert_true(is_valid_der(good))

        for pos in materialize[[0, 1, 2]]():
            var b = good.copy()
            b[pos] = b[pos] ^ 0xFF
            assert_false(is_valid_der(b))

        # the 0x02 tag introducing s
        var b2 = good.copy()
        b2[4 + rlen] = 0x03
        assert_false(is_valid_der(b2))

        # a wrong r length
        var b3 = good.copy()
        b3[3] = UInt8(rlen + 1)
        assert_false(is_valid_der(b3))


def test_negative_integers_are_rejected() raises:
    """DER integers are signed; r and s must be positive."""
    for rlen in range(1, INT_TOTAL):
        var slen = INT_TOTAL - rlen
        var b = build(rlen, slen)
        b[4] = 0x80  # r's first byte now reads as negative
        assert_false(is_valid_der(b))

        var b2 = build(rlen, slen)
        b2[6 + rlen] = 0xFF  # s negative
        assert_false(is_valid_der(b2))


def test_non_minimal_encoding_is_rejected() raises:
    """A leading zero is only legal when the next byte would read negative."""
    for rlen in range(2, INT_TOTAL):
        var slen = INT_TOTAL - rlen
        var b = build(rlen, slen)
        b[4] = 0x00
        b[5] = 0x42  # top bit clear, so the zero is redundant
        assert_false(is_valid_der(b))

        # ... but legal when it is needed.
        var ok = build(rlen, slen)
        ok[4] = 0x00
        ok[5] = 0x80
        assert_true(is_valid_der(ok))


def test_sighash_byte_is_unconstrained() raises:
    """Consensus does not check it; only policy does.

    Constraining it here would reject candidates a miner accepts, and would
    make the difficulty 2^-54 instead of the 2^-46.4 the scheme is built on.
    """
    for v in materialize[[0x00, 0x01, 0x41, 0x81, 0xFF]]():
        var b = build(6, 7)
        b[PUZZLE_LEN - 1] = UInt8(v)
        assert_true(is_valid_der(b))


def test_random_strings_are_essentially_never_valid() raises:
    """A sanity check on the difficulty.

    At 2^-46.4 a hit here would mean the predicate is far too permissive --
    which is the failure mode that would make a search "succeed" instantly and
    produce a transaction no miner would accept.
    """
    for _ in range(20000):
        var r = random_bytes(PUZZLE_LEN)
        var b = Candidate(fill=0)
        for i in range(PUZZLE_LEN):
            b[i] = r[i]
        assert_false(is_valid_der(b))


def test_leading_zeros_mode() raises:
    """The test-harness predicate, whose difficulty is a parameter."""
    var b = Candidate(fill=0xFF)
    assert_false(matches(b, PuzzleMode.LEADING_ZEROS, 1))

    b[0] = 0x00
    b[1] = 0x0F
    assert_true(matches(b, PuzzleMode.LEADING_ZEROS, 8))
    assert_true(matches(b, PuzzleMode.LEADING_ZEROS, 12))
    assert_false(matches(b, PuzzleMode.LEADING_ZEROS, 13))

    # Mode DER ignores the bit count entirely.
    assert_false(matches(b, PuzzleMode.DER, 0))
    assert_true(matches(build(6, 7), PuzzleMode.DER, 99))


def test_der_partial_is_a_prefix_of_the_full_test() raises:
    """Level 7 must be exactly `is_valid_der`, and each level must be implied
    by the next.

    If a lower level were not a relaxation of a higher one, a graduated solve
    would not be a partial solve of the real puzzle -- it would be a solve of
    something else, and the demonstration would be a lie.
    """
    for rlen in range(1, INT_TOTAL):
        var good = build(rlen, INT_TOTAL - rlen)
        for level in range(0, 8):
            assert_true(der_partial(good, level))
        assert_equal(der_partial(good, 7), is_valid_der(good))

    # Monotonic on random input: anything passing level k passes every level
    # below it.
    for _ in range(20000):
        var r = random_bytes(PUZZLE_LEN)
        var b = Candidate(fill=0)
        for i in range(PUZZLE_LEN):
            b[i] = r[i]
        var highest = 0
        for level in range(1, 8):
            if der_partial(b, level):
                highest = level
            else:
                break
        for level in range(0, highest + 1):
            assert_true(der_partial(b, level))
        assert_equal(der_partial(b, 7), is_valid_der(b))


def test_der_partial_levels_reject_at_the_right_byte() raises:
    var good = build(6, 7)
    var b1 = good.copy()
    b1[0] = 0x31
    assert_false(der_partial(b1, 1))

    var b2 = good.copy()
    b2[1] = 0x10
    assert_true(der_partial(b2, 1))
    assert_false(der_partial(b2, 2))

    var b3 = good.copy()
    b3[2] = 0x03
    assert_true(der_partial(b3, 2))
    assert_false(der_partial(b3, 3))

    var b4 = good.copy()
    b4[3] = 0  # rlen out of range
    assert_true(der_partial(b4, 3))
    assert_false(der_partial(b4, 4))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
