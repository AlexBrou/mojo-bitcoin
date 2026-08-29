"""BIP-32, against the published test vectors.

The vectors are the four chains from the BIP itself, every step of each, in
both xprv and xpub form. `tools/gen_vectors.py` reproduces them with an
independent pure-Python implementation, and its output was diffed against the
values in the BIP text before being committed.
"""

from std.testing import assert_equal, assert_raises, assert_true, TestSuite

from bitcoin.address import Network
from bitcoin.bip32 import (
    HARDENED,
    ExtendedPrivkey,
    derive_child,
    derive_path,
    parse_path,
)
from secp256k1.api import Secp256k1
from secp256k1.util import bytes_to_hex, hex_to_bytes
from tests.vec import rows_for


def test_derive_path() raises:
    var ctx = Secp256k1()
    var net = Network.mainnet()
    for r in rows_for("bip32.txt", "B32"):
        var m = ExtendedPrivkey.from_seed(hex_to_bytes(r.arg(0)))
        var k = derive_path(ctx, m, r.arg(1))
        assert_equal(k.serialize(ctx, net.xprv, True), r.arg(2))
        assert_equal(k.serialize(ctx, net.xpub, False), r.arg(3))
        assert_equal(bytes_to_hex(k.secret_bytes()), r.arg(4))
        assert_equal(bytes_to_hex(k.chain_code), r.arg(5))


def test_step_by_step_matches_whole_path() raises:
    """Walking one index at a time must equal deriving the path in one call."""
    var ctx = Secp256k1()
    var net = Network.mainnet()
    for r in rows_for("bip32.txt", "B32"):
        var m = ExtendedPrivkey.from_seed(hex_to_bytes(r.arg(0)))
        var cur = m.copy()
        for i in parse_path(r.arg(1)):
            cur = derive_child(ctx, cur, i)
        assert_equal(cur.serialize(ctx, net.xprv, True), r.arg(2))


def test_parse_path() raises:
    var p = parse_path("m/84'/0'/0'/0/5")
    assert_equal(len(p), 5)
    assert_equal(p[0], 84 + HARDENED)
    assert_equal(p[1], HARDENED)
    assert_equal(p[3], 0)
    assert_equal(p[4], 5)
    # h and H are accepted spellings of the apostrophe.
    assert_equal(parse_path("m/44h/0H/0'")[0], 44 + HARDENED)
    assert_equal(parse_path("m/44h/0H/0'")[1], HARDENED)
    # A leading m/ is optional, and "m" alone is the master key.
    assert_equal(len(parse_path("m")), 0)
    assert_equal(len(parse_path("0/1/2")), 3)
    assert_equal(parse_path("0/1/2")[2], 2)


def test_parse_path_rejects_nonsense() raises:
    for bad in materialize[
        [
            "m/",
            "m/a",
            "m//1",
            "m/1'/",
            "m/-1",
            "m/4294967296",
            "m/2147483648'",
            "m/1x",
        ]
    ]():
        with assert_raises():
            _ = parse_path(bad)


def test_seed_length_is_checked() raises:
    with assert_raises():
        _ = ExtendedPrivkey.from_seed(
            hex_to_bytes("0011223344556677")
        )  # 8 bytes
    with assert_raises():
        var too_long = List[UInt8](length=65, fill=1)
        _ = ExtendedPrivkey.from_seed(too_long)


def test_hardened_and_normal_children_differ() raises:
    """The whole point of hardening: index i and i|2^31 are unrelated keys."""
    var ctx = Secp256k1()
    var m = ExtendedPrivkey.from_seed(
        hex_to_bytes("000102030405060708090a0b0c0d0e0f")
    )
    var normal = derive_child(ctx, m, 0)
    var hardened = derive_child(ctx, m, HARDENED)
    assert_true(
        bytes_to_hex(normal.secret_bytes())
        != bytes_to_hex(hardened.secret_bytes())
    )
    assert_equal(normal.depth, 1)
    assert_equal(hardened.child_number, HARDENED)


def test_metadata() raises:
    """Depth, child number and parent fingerprint travel with the key."""
    var ctx = Secp256k1()
    var m = ExtendedPrivkey.from_seed(
        hex_to_bytes("000102030405060708090a0b0c0d0e0f")
    )
    assert_equal(m.depth, 0)
    assert_equal(m.parent_fingerprint, 0)
    var child = derive_path(ctx, m, "m/0'/1")
    assert_equal(child.depth, 2)
    assert_equal(child.child_number, 1)
    var parent = derive_path(ctx, m, "m/0'")
    assert_equal(child.parent_fingerprint, parent.fingerprint(ctx))


def test_clear() raises:
    var m = ExtendedPrivkey.from_seed(
        hex_to_bytes("000102030405060708090a0b0c0d0e0f")
    )
    m.clear()
    assert_equal(
        bytes_to_hex(m.secret_bytes()),
        "0000000000000000000000000000000000000000000000000000000000000000",
    )
    assert_equal(
        bytes_to_hex(m.chain_code),
        "0000000000000000000000000000000000000000000000000000000000000000",
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
