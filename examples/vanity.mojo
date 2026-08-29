"""Search a seed's own addresses for one containing a substring.

    ./tools/mojo.sh run examples/vanity.mojo -- --target sat
    ./tools/mojo.sh run examples/vanity.mojo -- --target peach --gpu
    ./tools/mojo.sh run examples/vanity.mojo -- --target 8ee --kind p2pkh --prefix
    ./tools/mojo.sh run examples/vanity.mojo -- --mnemonic "..." --target zap --count 2000000

Every address found is a normal BIP-32 child of the mnemonic at
m/84'/0'/0'/0/i. To use one, import the seed phrase into a wallet and let it
scan far enough down the chain — the index is printed with each hit.
"""

from std.sys import argv
from std.time import perf_counter_ns

from bitcoin.addrfast import AddrKind
from bitcoin.address import Network
from bitcoin.bip32 import ExtendedPrivkey
from bitcoin.bip39 import generate_mnemonic, mnemonic_to_seed, validate_mnemonic
from bitcoin.vanity import ChainKey, VanityHit, VanityTarget, search_cpu
from bitcoin.vanity_gpu import GpuVanity
from bitcoin.wordlist import Wordlist
from secp256k1.api import Secp256k1


def _kind_from(name: String) raises -> Int:
    if name == "p2wpkh" or name == "bech32" or name == "segwit":
        return AddrKind.P2WPKH
    if name == "p2pkh" or name == "legacy":
        return AddrKind.P2PKH
    if name == "p2sh" or name == "p2sh-p2wpkh" or name == "wrapped":
        return AddrKind.P2SH_P2WPKH
    raise Error(
        "unknown address kind '" + name + "'; use p2wpkh, p2pkh or p2sh"
    )


def _default_chain(kind: Int, testnet: Bool) -> String:
    var coin = String("1'") if testnet else String("0'")
    if kind == AddrKind.P2WPKH:
        return "m/84'/" + coin + "/0'/0"
    if kind == AddrKind.P2SH_P2WPKH:
        return "m/49'/" + coin + "/0'/0"
    return "m/44'/" + coin + "/0'/0"


def main() raises:
    var args = argv()
    var mnemonic = String("")
    var passphrase = String("")
    var target = String("")
    var kind_name = String("p2wpkh")
    var chain = String("")
    var testnet = False
    var prefix_only = False
    var start = 0
    var count = 200000
    var want = 1
    var use_gpu = False

    var i = 1
    while i < len(args):
        var a = String(args[i])
        if a == "--":
            i += 1
        elif a == "--mnemonic" and i + 1 < len(args):
            mnemonic = String(args[i + 1])
            i += 2
        elif a == "--passphrase" and i + 1 < len(args):
            passphrase = String(args[i + 1])
            i += 2
        elif a == "--target" and i + 1 < len(args):
            target = String(args[i + 1])
            i += 2
        elif a == "--kind" and i + 1 < len(args):
            kind_name = String(args[i + 1])
            i += 2
        elif a == "--chain" and i + 1 < len(args):
            chain = String(args[i + 1])
            i += 2
        elif a == "--start" and i + 1 < len(args):
            start = Int(String(args[i + 1]))
            i += 2
        elif a == "--count" and i + 1 < len(args):
            count = Int(String(args[i + 1]))
            i += 2
        elif a == "--want" and i + 1 < len(args):
            want = Int(String(args[i + 1]))
            i += 2
        elif a == "--gpu":
            use_gpu = True
            i += 1
        elif a == "--prefix":
            prefix_only = True
            i += 1
        elif a == "--testnet":
            testnet = True
            i += 1
        else:
            raise Error("unrecognized argument: " + a)

    if target == "":
        raise Error("--target is required, e.g. --target sat")

    var kind = _kind_from(kind_name)
    var net = Network.testnet() if testnet else Network.mainnet()
    if chain == "":
        chain = _default_chain(kind, testnet)

    var wl = Wordlist()
    if mnemonic == "":
        mnemonic = generate_mnemonic(wl, 12)
        print("generated a mnemonic:", mnemonic)
        print()
    elif not validate_mnemonic(wl, mnemonic):
        raise Error(
            "that mnemonic is not valid — check the words and the order"
        )

    # Rejects an impossible target before any work happens.
    var t = VanityTarget(target, kind, net, prefix_only=prefix_only)

    var ctx = Secp256k1()
    var seed = mnemonic_to_seed(mnemonic, passphrase)
    var master = ExtendedPrivkey.from_seed(seed)
    var ck = ChainKey.at_path(ctx, master, chain)
    master.clear()

    print("chain     :", chain + "/i")
    print(
        "looking for:",
        t.text(),
        "as a prefix" if prefix_only else "anywhere in the address",
    )
    print("kind      :", kind_name, "on", net.name)
    print("expected  : about", Int(t.expected_attempts()), "addresses per hit")
    print("searching : indices", start, "to", start + count - 1)

    var hits: List[VanityHit]
    var t0: Int
    var t1: Int
    var walked = count
    if use_gpu:
        # Uploading the comb table and running the self-test costs about 30 ms;
        # it is deliberately outside the timed region, since a real search
        # amortizes it over the whole run.
        var gpu = GpuVanity(ctx)
        print("device    :", gpu.device_name())
        print()
        t0 = perf_counter_ns()
        hits = gpu.search(ctx, ck, t, net, UInt32(start), count, want)
        t1 = perf_counter_ns()
        walked = gpu.examined
    else:
        print("device    : CPU, one core")
        print()
        t0 = perf_counter_ns()
        hits = search_cpu(ctx, ck, t, net, UInt32(start), count, want)
        t1 = perf_counter_ns()

    var elapsed = Float64(t1 - t0) / 1e9
    if len(hits) == 0:
        print("no match in", count, "addresses (", elapsed, "s )")
        print("try a longer --count, or a shorter target.")
    else:
        for h in hits:
            print("found at index", h.index)
            print("  address :", h.address)
            print("  path    :", h.path)
            print("  wif     :", h.wif)
            print()
        # Each side reports the rate over what it actually examined. The CPU
        # stops at the hit; the GPU finishes the chunk it was in, which is
        # usually more. Using the requested count for the GPU would overstate
        # it by whatever part of the last chunk went unused.
        var device_label = String("(GPU)")
        if not use_gpu:
            walked = Int(hits[len(hits) - 1].index) - start + 1
            device_label = String("(1 CPU core)")
        print(
            "searched",
            walked,
            "addresses in",
            elapsed,
            "s  =",
            Int(Float64(walked) / elapsed),
            "addresses/second",
            device_label,
        )
    ck.clear()
