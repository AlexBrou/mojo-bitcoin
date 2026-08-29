"""Generate a wallet and show the first few addresses of each kind.

    ./tools/mojo.sh run examples/wallet.mojo
    ./tools/mojo.sh run examples/wallet.mojo -- --words 24 --testnet
    ./tools/mojo.sh run examples/wallet.mojo -- --mnemonic "abandon ... about"

With no --mnemonic, a fresh one is generated from the kernel CSPRNG. That
mnemonic is real: anything sent to the addresses below is spendable only by
whoever has those words.
"""

from std.sys import argv

from bitcoin.address import (
    Network,
    p2pkh_address,
    p2sh_p2wpkh_address,
    p2wpkh_address,
    wif_encode,
)
from bitcoin.bip32 import ExtendedPrivkey, derive_path
from bitcoin.bip39 import generate_mnemonic, mnemonic_to_seed, validate_mnemonic
from bitcoin.wordlist import Wordlist
from secp256k1.api import Secp256k1


def main() raises:
    var args = argv()
    var mnemonic = String("")
    var passphrase = String("")
    var words = 12
    var testnet = False
    var count = 5

    var i = 1
    while i < len(args):
        var a = String(args[i])
        if a == "--":
            i += 1
            continue
        if a == "--mnemonic" and i + 1 < len(args):
            mnemonic = String(args[i + 1])
            i += 2
        elif a == "--passphrase" and i + 1 < len(args):
            passphrase = String(args[i + 1])
            i += 2
        elif a == "--words" and i + 1 < len(args):
            words = Int(String(args[i + 1]))
            i += 2
        elif a == "--count" and i + 1 < len(args):
            count = Int(String(args[i + 1]))
            i += 2
        elif a == "--testnet":
            testnet = True
            i += 1
        else:
            raise Error("unrecognized argument: " + a)

    var wl = Wordlist()
    var net = Network.testnet() if testnet else Network.mainnet()
    var generated = False
    if mnemonic == "":
        mnemonic = generate_mnemonic(wl, words)
        generated = True
    elif not validate_mnemonic(wl, mnemonic):
        raise Error(
            "that mnemonic is not valid — check the words and the order"
        )

    print("network   :", net.name)
    print("mnemonic  :", mnemonic)
    if passphrase != "":
        print("passphrase: (set)")
    if generated:
        print()
        print("  ^ generated from getentropy(2). Write it down; it is the only")
        print("    copy, and it controls every address below.")
    print()

    var ctx = Secp256k1()
    var seed = mnemonic_to_seed(mnemonic, passphrase)
    var master = ExtendedPrivkey.from_seed(seed)

    # BIP-84 is native segwit, BIP-49 wrapped segwit, BIP-44 legacy. Each has
    # its own purpose index, so the same seed gives three unrelated branches.
    var coin = String("1'") if testnet else String("0'")
    var chains = [
        "m/84'/" + coin + "/0'/0",
        "m/49'/" + coin + "/0'/0",
        "m/44'/" + coin + "/0'/0",
    ]
    var labels = [
        "native segwit (P2WPKH)",
        "wrapped segwit (P2SH-P2WPKH)",
        "legacy (P2PKH)",
    ]

    for c in range(3):
        print(labels[c], "—", chains[c] + "/i")
        for idx in range(count):
            var path = chains[c] + "/" + String(idx)
            var k = derive_path(ctx, master, path)
            var pub = k.pubkey(ctx)
            var addr: String
            if c == 0:
                addr = p2wpkh_address(pub, net)
            elif c == 1:
                addr = p2sh_p2wpkh_address(pub, net)
            else:
                addr = p2pkh_address(pub, net)
            print("  ", idx, addr, " ", wif_encode(k.secret_bytes(), net))
            k.clear()
        print()

    master.clear()
