"""Base58, Base58Check and Bech32, against the generator and BIP-173."""

from std.testing import assert_equal, assert_raises, assert_true, TestSuite

from bitcoin.encoding import (
    Bech32Variant,
    base58_decode,
    base58_encode,
    base58check_decode,
    base58check_encode,
    bech32_decode,
    bech32_encode,
    convert_bits,
    sha256d,
)
from secp256k1.util import bytes_to_hex, hex_to_bytes
from tests.vec import rows_for


def test_base58() raises:
    for r in rows_for("encoding.txt", "B58"):
        assert_equal(base58_encode(hex_to_bytes(r.arg(0))), r.arg(1))


def test_base58_roundtrip() raises:
    for r in rows_for("encoding.txt", "B58"):
        assert_equal(bytes_to_hex(base58_decode(r.arg(1))), r.arg(0))


def test_base58check() raises:
    for r in rows_for("encoding.txt", "B58CHECK"):
        assert_equal(base58check_encode(hex_to_bytes(r.arg(0))), r.arg(1))


def test_base58check_roundtrip() raises:
    for r in rows_for("encoding.txt", "B58CHECK"):
        assert_equal(bytes_to_hex(base58check_decode(r.arg(1))), r.arg(0))


def test_base58check_rejects_a_corrupted_string() raises:
    """Flipping one character must be caught by the checksum.

    This is the property the four checksum bytes exist for: a mistyped address
    should fail to decode rather than send funds somewhere unspendable.
    """
    for r in rows_for("encoding.txt", "B58CHECK"):
        var s = r.arg(1)
        # Swap the last character for a different one from the alphabet.
        var b = s.as_bytes()
        var last = b[len(b) - 1]
        var repl = String("Z") if last != 0x5A else String("Y")
        var broken = String(s[byte = 0 : s.byte_length() - 1]) + repl
        with assert_raises():
            _ = base58check_decode(broken)


def test_base58_rejects_characters_outside_the_alphabet() raises:
    with assert_raises():
        _ = base58_decode("abc0def")  # zero is not in the alphabet
    with assert_raises():
        _ = base58_decode("abcOdef")  # nor is capital O


def test_bech32_valid_strings() raises:
    """The BIP-173 checksum vectors, decoded and re-encoded."""
    for r in rows_for("encoding.txt", "BECH32OK"):
        var d = bech32_decode(r.arg(0))
        # Bound separately: passing two fields of the same tuple straight into
        # one call is an aliasing error.
        var hrp = d[0]
        var data = d[1].copy()
        var variant = d[2]
        assert_equal(
            bech32_encode(hrp, data, variant), String(r.arg(0)).lower()
        )


def test_bech32_invalid_strings() raises:
    for r in rows_for("encoding.txt", "BECH32BAD"):
        with assert_raises():
            _ = bech32_decode(r.arg(0))


def test_convert_bits_rejects_bad_padding() raises:
    """5 -> 8 must not pad, and must reject a non-zero remainder.

    Accepting it would let two different bech32 strings decode to the same
    witness program, which is the malleability BIP-173 closes.
    """
    var data = List[UInt8]()
    for _ in range(4):
        data.append(31)
    with assert_raises():
        _ = convert_bits[5, 8, False](data)


def test_convert_bits_roundtrip() raises:
    for n in range(1, 40):
        var b = List[UInt8]()
        for i in range(n):
            b.append(UInt8((i * 37 + 11) & 0xFF))
        var five = convert_bits[8, 5, True](b)
        var back = convert_bits[5, 8, False](five)
        assert_equal(bytes_to_hex(back), bytes_to_hex(b))


def test_sha256d() raises:
    # The genesis block's merkle root is the double-SHA256 of its coinbase tx,
    # but the simplest fixed point is the double hash of the empty string.
    assert_equal(
        bytes_to_hex(sha256d("".as_bytes())),
        "5df6e0e2761359d30a8275058e299fcc0381534545f55cf43e41983f5d4c9456",
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
