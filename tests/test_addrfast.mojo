"""The allocation-free encoders against the readable ones.

`addrfast.mojo` exists only to be fast, so the only thing that matters about it
is that it agrees with `address.mojo` exactly, on every input. Any divergence
here means the vanity search is reporting addresses that are not the addresses
the wallet will show.

This is the same discipline `gpu32.mojo` follows in the secp256k1 dependency:
the second implementation is tested against the first on the CPU, so that when
it later runs somewhere harder to debug, an arithmetic difference has already
been ruled out.
"""

from std.testing import assert_equal, assert_false, assert_true, TestSuite

from bitcoin.addrfast import (
    ADDR_CAP,
    AddrBuf,
    AddrKind,
    HRP_LEN,
    Hash160,
    contains,
    hash160_into,
    p2pkh_into,
    p2sh_p2wpkh_into,
    p2wpkh_into,
    serialize33_into,
    starts_at,
)
from bitcoin.address import (
    Network,
    hash160,
    p2pkh_address,
    p2sh_p2wpkh_address,
    p2wpkh_address,
)
from bitcoin.encoding import base58check_encode
from bitcoin.vanity import _buf_to_string
from secp256k1.api import Secp256k1
from secp256k1.util import bytes_to_hex, hex_to_bytes
from tests.vec import rows_for


def _hrp(net: Network) -> Array[UInt8, HRP_LEN]:
    var out = Array[UInt8, HRP_LEN](uninitialized=True)
    var b = net.hrp.as_bytes()
    for i in range(HRP_LEN):
        out[i] = b[i]
    return out^


def test_serialize33_matches() raises:
    var ctx = Secp256k1()
    for r in rows_for("address.txt", "ADDR"):
        var p = ctx.pubkey_parse(hex_to_bytes(r.arg(0)))
        assert_true(p[1])
        assert_equal(bytes_to_hex(serialize33_into(p[0])), r.arg(0))


def test_hash160_matches() raises:
    for r in rows_for("address.txt", "H160"):
        var d = hex_to_bytes(r.arg(0))
        assert_equal(bytes_to_hex(hash160_into(d)), r.arg(1))
        assert_equal(bytes_to_hex(hash160_into(d)), bytes_to_hex(hash160(d)))


def test_encoders_match_the_readable_path() raises:
    var ctx = Secp256k1()
    for net_is_main in materialize[[True, False]]():
        var net = Network.mainnet() if net_is_main else Network.testnet()
        var op = String("ADDR") if net_is_main else String("TADDR")
        for r in rows_for("address.txt", op):
            var p = ctx.pubkey_parse(hex_to_bytes(r.arg(0)))
            var h = hash160_into(serialize33_into(p[0]))
            var buf = AddrBuf(fill=0)

            var n = p2wpkh_into(h, _hrp(net), buf)
            assert_equal(_buf_to_string(buf, n), p2wpkh_address(p[0], net))
            assert_equal(_buf_to_string(buf, n), r.arg(3))

            n = p2pkh_into(h, net.p2pkh, buf)
            assert_equal(_buf_to_string(buf, n), p2pkh_address(p[0], net))
            assert_equal(_buf_to_string(buf, n), r.arg(1))

            n = p2sh_p2wpkh_into(h, net.p2sh, buf)
            assert_equal(_buf_to_string(buf, n), p2sh_p2wpkh_address(p[0], net))
            assert_equal(_buf_to_string(buf, n), r.arg(2))


def test_base58_leading_zero_bytes() raises:
    """A HASH160 starting with zero bytes must produce the extra leading "1"s.

    Long division drops leading zeros, so they are re-added by hand. Getting
    that wrong yields an address one character short that still passes its own
    checksum, which is why it gets its own test.
    """
    var net = Network.mainnet()
    var buf = AddrBuf(fill=0)
    for zeros in range(0, 4):
        var h = Hash160(fill=0)
        for i in range(zeros, 20):
            h[i] = UInt8(0x40 + i)
        var n = p2pkh_into(h, net.p2pkh, buf)
        var s = _buf_to_string(buf, n)
        # One "1" for the version byte, plus one per leading zero of the hash.
        var ones = 0
        var b = s.as_bytes()
        while ones < len(b) and b[ones] == 0x31:
            ones += 1
        assert_true(ones >= zeros + 1)

        # And it still agrees with the readable encoder.
        var payload = List[UInt8]()
        payload.append(net.p2pkh)
        for i in range(20):
            payload.append(h[i])
        assert_equal(s, base58check_encode(payload))


def test_contains() raises:
    var buf = AddrBuf(fill=0)
    var hay = "bc1qabcdefgh"
    var hb = hay.as_bytes()
    for i in range(len(hb)):
        buf[i] = hb[i]

    def needle(s: String) -> Array[UInt8, 32]:
        var out = Array[UInt8, 32](fill=0)
        var b = s.as_bytes()
        for i in range(len(b)):
            out[i] = b[i]
        return out^

    assert_true(contains(buf, len(hb), needle("abc"), 3, 4, False))
    assert_true(contains(buf, len(hb), needle("fgh"), 3, 4, False))
    assert_false(contains(buf, len(hb), needle("xyz"), 3, 4, False))
    # from_pos must exclude the shared prefix: "bc1q" is not a match.
    assert_false(contains(buf, len(hb), needle("bc1q"), 4, 4, False))
    # Case folding.
    assert_true(contains(buf, len(hb), needle("ABC"), 3, 4, True))
    assert_false(contains(buf, len(hb), needle("ABC"), 3, 4, False))
    # A needle longer than what is left cannot match.
    assert_false(contains(buf, len(hb), needle("abcdefghijk"), 11, 4, False))


def test_starts_at() raises:
    var buf = AddrBuf(fill=0)
    var hay = "bc1qzzztop"
    var hb = hay.as_bytes()
    for i in range(len(hb)):
        buf[i] = hb[i]

    def needle(s: String) -> Array[UInt8, 32]:
        var out = Array[UInt8, 32](fill=0)
        var b = s.as_bytes()
        for i in range(len(b)):
            out[i] = b[i]
        return out^

    assert_true(starts_at(buf, len(hb), needle("zzz"), 3, 4, False))
    # "top" is present but not at position 4, so prefix mode must reject it.
    assert_false(starts_at(buf, len(hb), needle("top"), 3, 4, False))
    assert_true(contains(buf, len(hb), needle("top"), 3, 4, False))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
