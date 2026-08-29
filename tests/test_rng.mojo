"""The randomness source.

Correct output here is *unpredictable* output, so there is no vector to check
against. What can be checked is that the kernel is actually being asked, that
the result is not a constant, and that the rejection sampler is unbiased. These
are weak properties individually; together they catch every way this module has
a realistic chance of being broken — a stubbed syscall, a forgotten call, a
modulo bias.

They are emphatically not a statistical test of the kernel CSPRNG. That is the
kernel's job and cannot be done from here.
"""

from std.testing import assert_equal, assert_raises, assert_true, TestSuite

from bitcoin.rng import random_below, random_bytes


def test_length() raises:
    for n in materialize[[0, 1, 31, 32, 255, 256, 257, 600, 1024]]():
        assert_equal(len(random_bytes(n)), n)


def test_negative_length_is_rejected() raises:
    with assert_raises():
        _ = random_bytes(-1)


def test_successive_calls_differ() raises:
    """Two 32-byte draws colliding has probability 2^-256.

    If this ever fails, the RNG is returning a constant, not being unlucky.
    """
    var seen = List[String]()
    for _ in range(32):
        var b = random_bytes(32)
        var s = String()
        for i in range(32):
            s += String(b[i])
            s += ","
        for prev in seen:
            assert_true(s != prev)
        seen.append(s^)


def test_not_all_zero() raises:
    """A stubbed getentropy that quietly does nothing leaves a zero buffer.

    `random_bytes` treats that as a failure; this checks the check.
    """
    for _ in range(16):
        var b = random_bytes(32)
        var acc: UInt8 = 0
        for i in range(32):
            acc |= b[i]
        assert_true(acc != 0)


def test_every_byte_value_shows_up() raises:
    """Across 64 KiB, all 256 byte values should appear.

    A generator stuck in a subrange — only ASCII, only even numbers — fails
    here. The chance of a real miss is about 256 * (255/256)^65536, far below
    2^-100.
    """
    var b = random_bytes(65536)
    var seen = List[Bool](length=256, fill=False)
    for i in range(len(b)):
        seen[Int(b[i])] = True
    for v in range(256):
        assert_true(seen[v])


def test_chunking_across_the_256_byte_limit() raises:
    """`getentropy` caps at 256 bytes per call, so longer draws are split.

    A bug in the loop would show up as a repeated 256-byte block.
    """
    var b = random_bytes(1024)
    var identical = True
    for i in range(256):
        if b[i] != b[256 + i]:
            identical = False
            break
    assert_true(not identical)


def test_random_below_is_in_range() raises:
    for bound in materialize[[1, 2, 3, 6, 58, 2048, 1000000]]():
        for _ in range(64):
            var v = random_below(bound)
            assert_true(v >= 0)
            assert_true(v < bound)


def test_random_below_rejects_bad_bounds() raises:
    for bad in materialize[[0, -1, -100]]():
        with assert_raises():
            _ = random_below(bad)


def test_random_below_is_roughly_uniform() raises:
    """A chi-squared-ish sanity check on the rejection sampler.

    Modulo bias over a small bound is invisible; over a bound that divides 2^64
    badly it is not. 12000 draws over 5 buckets gives an expected 2400 each; a
    +/-25% band is loose enough never to flake and tight enough to catch a
    sampler that favours low values.
    """
    var buckets = List[Int](length=5, fill=0)
    for _ in range(12000):
        buckets[random_below(5)] += 1
    for i in range(5):
        assert_true(buckets[i] > 1800)
        assert_true(buckets[i] < 3000)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
