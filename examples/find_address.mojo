"""Find an address of your seed that contains a substring — CPU.

    ./tools/mojo.sh run examples/find_address.mojo

Nothing exotic is happening: this walks m/84'/0'/0'/0/i for increasing i and
checks each address. The result is an ordinary child of the same seed phrase,
spendable by any wallet that scans far enough down the chain.

See examples/find_address_gpu.mojo for the same search on the GPU.
"""

from std.time import perf_counter_ns

from bitcoin.addrfast import AddrKind
from bitcoin.address import Network
from bitcoin.bip32 import ExtendedPrivkey
from bitcoin.bip39 import mnemonic_to_seed
from bitcoin.vanity import ChainKey, VanityTarget, search_cpu
from secp256k1.api import Secp256k1

comptime MNEMONIC = (
    "abandon abandon abandon abandon abandon abandon abandon abandon abandon"
    " abandon abandon about"
)


def main() raises:
    var ctx = Secp256k1()
    var net = Network.mainnet()

    var seed = mnemonic_to_seed(MNEMONIC, "")
    var master = ExtendedPrivkey.from_seed(seed)

    # ChainKey is the parent prepared for bulk derivation: it holds the chain
    # code, the parent secret already parsed, and the parent public key, so the
    # search loop does not recompute any of them per candidate.
    var ck = ChainKey.at_path(ctx, master, "m/84'/0'/0'/0")
    master.clear()

    for want in materialize[["sky", "alex", "peach"]]():
        # Building the target validates it. A bech32 address cannot contain
        # 1, b, i or o, so an impossible request fails here rather than running
        # forever.
        var target = VanityTarget(want, AddrKind.P2WPKH, net)
        print('looking for "' + want + '"')
        print(
            "   expect about",
            Int(target.expected_attempts()),
            "addresses per hit",
        )

        var t0 = perf_counter_ns()
        var hits = search_cpu(ctx, ck, target, net, 0, 2000000, 1)
        var t1 = perf_counter_ns()

        if len(hits) == 0:
            print("   nothing in 2,000,000 addresses")
        else:
            print("   found   :", hits[0].address)
            print("   path    :", hits[0].path)
            print("   wif     :", hits[0].wif)
            print(
                "   took    :",
                Float64(t1 - t0) / 1e9,
                "s  (index",
                hits[0].index,
                ")",
            )
        print()

    ck.clear()
