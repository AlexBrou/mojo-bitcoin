"""Addresses, WIF and HASH160, against generated and published vectors."""

from std.testing import assert_equal, assert_raises, assert_true, TestSuite

from bitcoin.address import (
    Network,
    hash160,
    p2pkh_address,
    p2sh_p2wpkh_address,
    p2wpkh_address,
    pubkey_hash,
    wif_encode,
)
from bitcoin.encoding import base58check_decode, bech32_decode, convert_bits
from secp256k1.api import Secp256k1
from secp256k1.util import bytes_to_hex, hex_to_bytes
from tests.vec import rows_for


def test_hash160() raises:
    for r in rows_for("address.txt", "H160"):
        assert_equal(bytes_to_hex(hash160(hex_to_bytes(r.arg(0)))), r.arg(1))


def test_mainnet_addresses() raises:
    var ctx = Secp256k1()
    var net = Network.mainnet()
    for r in rows_for("address.txt", "ADDR"):
        var p = ctx.pubkey_parse(hex_to_bytes(r.arg(0)))
        assert_true(p[1])
        assert_equal(p2pkh_address(p[0], net), r.arg(1))
        assert_equal(p2sh_p2wpkh_address(p[0], net), r.arg(2))
        assert_equal(p2wpkh_address(p[0], net), r.arg(3))


def test_testnet_addresses() raises:
    """A hard-coded mainnet version byte would only show up here."""
    var ctx = Secp256k1()
    var net = Network.testnet()
    for r in rows_for("address.txt", "TADDR"):
        var p = ctx.pubkey_parse(hex_to_bytes(r.arg(0)))
        assert_true(p[1])
        assert_equal(p2pkh_address(p[0], net), r.arg(1))
        assert_equal(p2sh_p2wpkh_address(p[0], net), r.arg(2))
        assert_equal(p2wpkh_address(p[0], net), r.arg(3))


def test_wif_matches_the_key_that_made_the_pubkey() raises:
    """WIF is checked against the vector's own key.

    The vector rows carry (pubkey, addresses, wif) for one key. Re-deriving the
    pubkey from the WIF payload and comparing closes the loop without needing
    the private key as a separate column.
    """
    var ctx = Secp256k1()
    for net_is_main in materialize[[True, False]]():
        var net = Network.mainnet() if net_is_main else Network.testnet()
        var op = String("ADDR") if net_is_main else String("TADDR")
        for r in rows_for("address.txt", op):
            var payload = base58check_decode(r.arg(4))
            assert_equal(len(payload), 34)  # version, 32-byte key, 0x01
            assert_equal(payload[0], net.wif)
            assert_equal(payload[33], 0x01)  # compressed-pubkey marker
            var key = List[UInt8]()
            for i in range(1, 33):
                key.append(payload[i])
            var pub = ctx.pubkey_create(key)
            assert_true(pub[1])
            assert_equal(bytes_to_hex(pub[0].serialize33()), r.arg(0))
            # And re-encoding the key reproduces the WIF exactly.
            assert_equal(wif_encode(key, net), r.arg(4))


def test_wif_length_is_checked() raises:
    var net = Network.mainnet()
    with assert_raises():
        _ = wif_encode(hex_to_bytes("0011"), net)


def test_p2wpkh_decodes_back_to_the_hash() raises:
    """The address must commit to exactly the HASH160 it was built from."""
    var ctx = Secp256k1()
    var net = Network.mainnet()
    for r in rows_for("address.txt", "ADDR"):
        var p = ctx.pubkey_parse(hex_to_bytes(r.arg(0)))
        var addr = p2wpkh_address(p[0], net)
        var d = bech32_decode(addr)
        var hrp = d[0]
        var data = d[1].copy()
        assert_equal(hrp, "bc")
        assert_equal(data[0], 0)  # witness version 0
        var rest = List[UInt8]()
        for i in range(1, len(data)):
            rest.append(data[i])
        var prog = convert_bits[5, 8, False](rest)
        assert_equal(bytes_to_hex(prog), bytes_to_hex(pubkey_hash(p[0])))


def test_networks_disagree() raises:
    """The same key must not produce the same address on both networks."""
    var ctx = Secp256k1()
    var r = rows_for("address.txt", "ADDR")[0].copy()
    var p = ctx.pubkey_parse(hex_to_bytes(r.arg(0)))
    assert_true(
        p2wpkh_address(p[0], Network.mainnet())
        != p2wpkh_address(p[0], Network.testnet())
    )
    assert_true(
        p2pkh_address(p[0], Network.mainnet())
        != p2pkh_address(p[0], Network.testnet())
    )


def test_bip84_published_vectors() raises:
    """BIP-84's own three addresses, spelled out.

    These come from the BIP text rather than from the generator, so a mistake
    that made it into both the generator and the port would still be caught.
    """
    var ctx = Secp256k1()
    var net = Network.mainnet()
    var pubs = [
        "0330d54fd0dd420a6e5f8d3624f5f3482cae350f79d5f0753bf5beef9c2d91af3c",
        "03e775fd51f0dfb8cd865d9ff1cca2a158cf651fe997fdc9fee9c1d3b5e995ea77",
        "03025324888e429ab8e3dbaf1f7802648b9cd01e9b418485c5fa4c1b9b5700e1a6",
    ]
    var addrs = [
        "bc1qcr8te4kr609gcawutmrza0j4xv80jy8z306fyu",
        "bc1qnjg0jd8228aq7egyzacy8cys3knf9xvrerkf9g",
        "bc1q8c6fshw2dlwun7ekn9qwf37cu2rn755upcp6el",
    ]
    for i in range(3):
        var p = ctx.pubkey_parse(hex_to_bytes(pubs[i]))
        assert_true(p[1])
        assert_equal(p2wpkh_address(p[0], net), addrs[i])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
