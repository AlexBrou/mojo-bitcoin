"""HASH160 and the three address encodings this library produces.

| kind    | script         | encoding     | mainnet prefix |
|---------|----------------|--------------|----------------|
| P2PKH   | pay to pubkey hash | Base58Check | `1`         |
| P2SH-P2WPKH | wrapped segwit | Base58Check | `3`         |
| P2WPKH  | native segwit v0   | Bech32      | `bc1q`      |

Taproot (P2TR) is not here: it needs x-only keys and BIP-341 tweaking, which
the secp256k1 dependency does not expose yet.
"""

from sha256 import sha256

from secp256k1.group import Ge

from .encoding import (
    Bech32Variant,
    base58check_encode,
    bech32_encode,
    convert_bits,
)
from .ripemd160 import ripemd160


@fieldwise_init
struct Network(Copyable, ImplicitlyCopyable, Movable):
    """The per-network magic bytes.

    `wif` and the version bytes are needed as much as the address prefixes:
    an address encoded with mainnet magic and a key exported with testnet magic
    is a mistake that only shows up when someone tries to import the wallet.
    """

    var name: String
    var p2pkh: UInt8
    var p2sh: UInt8
    var wif: UInt8
    var hrp: String
    # BIP-32 serialization versions. bip84 (zprv/zpub) and bip49 (yprv/ypub)
    # are the SLIP-132 variants; they describe the same key, and only change
    # which script type a wallet assumes on import.
    var xprv: UInt32
    var xpub: UInt32
    var yprv: UInt32
    var ypub: UInt32
    var zprv: UInt32
    var zpub: UInt32

    @staticmethod
    def mainnet() -> Network:
        return Network(
            "mainnet",
            0x00,
            0x05,
            0x80,
            "bc",
            0x0488ADE4,
            0x0488B21E,
            0x049D7878,
            0x049D7CB2,
            0x04B2430C,
            0x04B24746,
        )

    @staticmethod
    def testnet() -> Network:
        return Network(
            "testnet",
            0x6F,
            0xC4,
            0xEF,
            "tb",
            0x04358394,
            0x043587CF,
            0x044A4E28,
            0x044A5262,
            0x045F18BC,
            0x045F1CF6,
        )


def hash160(data: Span[UInt8, _]) -> List[UInt8]:
    """RIPEMD160(SHA256(data)), the 20-byte hash behind every address here."""
    var h = ripemd160(sha256(data))
    var out = List[UInt8](capacity=20)
    for i in range(20):
        out.append(h[i])
    return out^


def pubkey_hash(pubkey: Ge) -> List[UInt8]:
    """HASH160 of the *compressed* public key.

    Compressed only, deliberately. Uncompressed keys hash to a different
    address, and generating both from one key is a well-known way to lose
    funds; nothing in this library produces the uncompressed form.
    """
    return hash160(pubkey.serialize33())


def p2pkh_address(pubkey: Ge, net: Network) -> String:
    """A legacy `1...` address."""
    var payload = List[UInt8](capacity=21)
    payload.append(net.p2pkh)
    payload += hash160(pubkey.serialize33())
    return base58check_encode(payload)


def p2wpkh_address(pubkey: Ge, net: Network) raises -> String:
    """A native segwit v0 `bc1q...` address."""
    var prog = hash160(pubkey.serialize33())
    var data = List[UInt8](capacity=33)
    data.append(0)  # witness version 0
    data += convert_bits[8, 5, True](prog)
    return bech32_encode(net.hrp, data, Bech32Variant.BECH32)


def p2sh_p2wpkh_address(pubkey: Ge, net: Network) -> String:
    """A wrapped-segwit `3...` address.

    The redeem script is the 22-byte witness program `OP_0 PUSH20 <hash160>`,
    and the address commits to *its* hash, not the key's.
    """
    var prog = hash160(pubkey.serialize33())
    var redeem = List[UInt8](capacity=22)
    redeem.append(0x00)
    redeem.append(0x14)
    redeem += prog.copy()

    var payload = List[UInt8](capacity=21)
    payload.append(net.p2sh)
    payload += hash160(redeem)
    return base58check_encode(payload)


def wif_encode(seckey32: Span[UInt8, _], net: Network) raises -> String:
    """Export a private key in Wallet Import Format, compressed-pubkey form.

    The trailing 0x01 is what tells an importing wallet to derive the
    compressed public key — omit it and every address changes.
    """
    if len(seckey32) != 32:
        raise Error("a private key is 32 bytes")
    var payload = List[UInt8](capacity=34)
    payload.append(net.wif)
    for i in range(32):
        payload.append(seckey32[i])
    payload.append(0x01)
    return base58check_encode(payload)
