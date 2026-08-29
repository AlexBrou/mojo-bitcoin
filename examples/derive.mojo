"""Derive key pairs from a derivation path.

    ./tools/mojo.sh run examples/derive.mojo

Uses the all-abandon test mnemonic so the output is checkable against the
published BIP-44 / BIP-49 / BIP-84 vectors. Swap in your own with
`generate_mnemonic` — see examples/seed.mojo.
"""

from bitcoin.address import (
    Network,
    p2pkh_address,
    p2sh_p2wpkh_address,
    p2wpkh_address,
    wif_encode,
)
from bitcoin.bip32 import ExtendedPrivkey, derive_path
from bitcoin.bip39 import mnemonic_to_seed
from secp256k1.api import Secp256k1
from secp256k1.util import bytes_to_hex

comptime MNEMONIC = (
    "abandon abandon abandon abandon abandon abandon abandon abandon abandon"
    " abandon abandon about"
)


def main() raises:
    # Secp256k1 owns the precomputed generator table, so build it once and
    # keep it -- constructing it costs about a thousand point operations.
    var ctx = Secp256k1()
    var net = Network.mainnet()

    var seed = mnemonic_to_seed(MNEMONIC, "")
    var master = ExtendedPrivkey.from_seed(seed)

    print("master xprv:", master.serialize(ctx, net.xprv, True))
    print()

    # One key, from one path. The apostrophe marks a hardened step; `h` and `H`
    # are accepted spellings of it.
    var key = derive_path(ctx, master, "m/84'/0'/0'/0/0")
    print("m/84'/0'/0'/0/0")
    print("  private :", bytes_to_hex(key.secret_bytes()))
    print("  wif     :", wif_encode(key.secret_bytes(), net))
    print("  public  :", bytes_to_hex(key.pubkey(ctx).serialize33()))
    print("  address :", p2wpkh_address(key.pubkey(ctx), net))
    print()

    # The purpose index at the front of the path is what selects the address
    # type by convention: 84' native segwit, 49' wrapped, 44' legacy. They are
    # unrelated branches of the same seed.
    print("the same seed, three conventions:")
    var k84 = derive_path(ctx, master, "m/84'/0'/0'/0/0")
    var k49 = derive_path(ctx, master, "m/49'/0'/0'/0/0")
    var k44 = derive_path(ctx, master, "m/44'/0'/0'/0/0")
    print("  m/84' :", p2wpkh_address(k84.pubkey(ctx), net))
    print("  m/49' :", p2sh_p2wpkh_address(k49.pubkey(ctx), net))
    print("  m/44' :", p2pkh_address(k44.pubkey(ctx), net))
    print()

    # Walking a receiving chain is just the last index changing.
    print("first five receiving addresses on m/84'/0'/0'/0:")
    for i in range(5):
        var k = derive_path(ctx, master, "m/84'/0'/0'/0/" + String(i))
        print("  ", i, p2wpkh_address(k.pubkey(ctx), net))
        k.clear()

    # Wipe what is no longer needed. Uses volatile stores, so the optimizer
    # cannot delete the wipe -- see tools/check_scrub.sh.
    master.clear()
