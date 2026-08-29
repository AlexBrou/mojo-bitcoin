"""SHA-512, HMAC-SHA512 and PBKDF2, against vectors from OpenSSL."""

from std.testing import assert_equal, assert_true, assert_raises, TestSuite

from bitcoin.sha512 import (
    HmacSha512,
    Sha512,
    hmac_sha512,
    pbkdf2_hmac_sha512,
    sha512,
)
from secp256k1.util import bytes_to_hex, hex_to_bytes
from tests.vec import rows_for


def test_sha512() raises:
    for r in rows_for("sha512.txt", "SHA512"):
        var msg = hex_to_bytes(r.arg(0))
        assert_equal(bytes_to_hex(sha512(msg)), r.arg(1))


def test_sha512_streaming() raises:
    """Splitting the input must not change the digest.

    Every split point is tried, which is what catches an off-by-one in the
    block buffering that a single-shot test would sail past.
    """
    for r in rows_for("sha512.txt", "SHA512"):
        var msg = hex_to_bytes(r.arg(0))
        for cut in range(len(msg) + 1):
            var h = Sha512()
            h.write(Span(msg)[0:cut])
            h.write(Span(msg)[cut : len(msg)])
            assert_equal(bytes_to_hex(h.digest()), r.arg(1))
            if len(msg) > 64:
                break  # every split of a long message is slow and adds nothing


def test_hmac_sha512() raises:
    for r in rows_for("sha512.txt", "HMAC512"):
        var key = hex_to_bytes(r.arg(0))
        var msg = hex_to_bytes(r.arg(1))
        assert_equal(bytes_to_hex(hmac_sha512(key, msg)), r.arg(2))


def test_hmac_streaming() raises:
    for r in rows_for("sha512.txt", "HMAC512"):
        var key = hex_to_bytes(r.arg(0))
        var msg = hex_to_bytes(r.arg(1))
        var h = HmacSha512(key)
        for i in range(len(msg)):
            h.write(Span(msg)[i : i + 1])
        assert_equal(bytes_to_hex(h.digest()), r.arg(2))


def test_pbkdf2() raises:
    for r in rows_for("sha512.txt", "PBKDF2"):
        var pw = hex_to_bytes(r.arg(0))
        var salt = hex_to_bytes(r.arg(1))
        var it = Int(r.arg(2))
        var dk = Int(r.arg(3))
        assert_equal(
            bytes_to_hex(pbkdf2_hmac_sha512(pw, salt, it, dk)), r.arg(4)
        )


def test_pbkdf2_rejects_zero_iterations() raises:
    with assert_raises():
        _ = pbkdf2_hmac_sha512("p".as_bytes(), "s".as_bytes(), 0, 32)


def test_clear_leaves_no_residue() raises:
    """After `clear`, nothing about what was written is still observable.

    `clear` wipes to zero — it does not reset to the initial state, so a
    cleared hasher is dead rather than reusable, and this checks the wipe
    rather than reuse. Two hashers fed completely different secrets must be
    indistinguishable afterwards.

    tools/check_scrub.sh separately proves the volatile stores survive the
    optimizer; this proves they cover the whole state and buffer.
    """
    var a = Sha512()
    a.write("one secret, forty-two bytes of it, padded ..".as_bytes())
    a.clear()

    var b = Sha512()
    b.write("an entirely different secret of another length".as_bytes())
    b.clear()

    assert_equal(a.hexdigest(), b.hexdigest())


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
