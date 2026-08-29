"""The same substring search, on the GPU.

    ./tools/mojo.sh run examples/find_address_gpu.mojo

One kernel thread does the whole pipeline for one derivation index — HMAC,
scalar add, k*G, field inversion, HASH160, bech32, substring test — and writes
back a single byte. Nothing else crosses the bus.

Every hit the GPU reports is re-derived on the CPU before it is printed, so an
address that came out of this is one the CPU agrees exists.

Needs a Metal or CUDA device. On macOS that also means the Metal Toolchain
component: `xcodebuild -downloadComponent MetalToolchain`.
"""

from std.time import perf_counter_ns

from bitcoin.addrfast import AddrKind
from bitcoin.address import Network
from bitcoin.bip32 import ExtendedPrivkey
from bitcoin.bip39 import mnemonic_to_seed
from bitcoin.vanity import ChainKey, VanityTarget
from bitcoin.vanity_gpu import GpuVanity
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
    var ck = ChainKey.at_path(ctx, master, "m/84'/0'/0'/0")
    master.clear()

    # Building this uploads the generator comb table and runs a known-answer
    # self-test. The self-test is not optional: Metal silently skips a launch
    # it cannot host and leaves the output zeroed, which for a vanity search is
    # indistinguishable from "no address matched".
    var gpu = GpuVanity(ctx)
    print("device:", gpu.device_name())
    print()

    for want in materialize[["sky", "alex", "peach"]]():
        var target = VanityTarget(want, AddrKind.P2WPKH, net)
        print('looking for "' + want + '"')

        var t0 = perf_counter_ns()
        var hits = gpu.search(ctx, ck, target, net, 0, 2000000, 1)
        var t1 = perf_counter_ns()

        if len(hits) == 0:
            print("   nothing in 2,000,000 addresses")
        else:
            print("   found   :", hits[0].address)
            print("   path    :", hits[0].path)
            print("   wif     :", hits[0].wif)
            print("   took    :", Float64(t1 - t0) / 1e9, "s")
        print()

    ck.clear()
