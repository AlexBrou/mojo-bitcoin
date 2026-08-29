"""CPU benchmarks, stage by stage.

Run with:  ./tools/mojo.sh run bench/bench.mojo

Two rules inherited from mojo-secp256k1's notes, both learned the hard way:

* **Chain every output into the next input.** With a loop-invariant argument
  the optimizer hoists the call clean out of the timing loop and the result is
  a number near zero that means nothing.
* **Compare the same thing.** The per-address figure at the bottom is the one
  that matters for the vanity search, and it is measured through the exact code
  path the searcher uses — not by adding up the stages, which would miss the
  allocation and dispatch the real loop does or does not do.
"""

from std.time import perf_counter_ns

from bitcoin.addrfast import (
    AddrBuf,
    AddrKind,
    HRP_LEN,
    hash160_into,
    p2pkh_into,
    p2wpkh_into,
    serialize33_into,
)
from bitcoin.address import Network, p2wpkh_address
from bitcoin.bip32 import ExtendedPrivkey, derive_child, derive_path
from bitcoin.bip39 import mnemonic_to_seed
from bitcoin.ripemd160 import ripemd160
from bitcoin.sha512 import hmac_sha512, pbkdf2_hmac_sha512, sha512

from bitcoin.vanity import ChainKey, VanityTarget, count_matches_cpu
from sha256 import sha256
from secp256k1.api import Secp256k1

comptime MNEMONIC = (
    "abandon abandon abandon abandon abandon abandon abandon abandon abandon"
    " abandon abandon about"
)


def report(name: String, ns: Int, iters: Int):
    var per = Float64(ns) / Float64(iters)
    var unit = String("ns")
    var value = per
    if per >= 1e6:
        value = per / 1e6
        unit = "ms"
    elif per >= 1e3:
        value = per / 1e3
        unit = "us"
    print("  ", name, ":", value, unit, " (", iters, "iterations )")


def bench_hashes() raises:
    print("hashing")
    var data = List[UInt8](length=64, fill=0x61)

    var n = 200000
    var t0 = perf_counter_ns()
    for _ in range(n):
        var d = sha512(data)
        data[0] = d[0]  # chain, so the call cannot be hoisted
    var t1 = perf_counter_ns()
    report("sha512 (64 B)", t1 - t0, n)

    var t2 = perf_counter_ns()
    for _ in range(n):
        var d = ripemd160(data)
        data[0] = d[0]
    var t3 = perf_counter_ns()
    report("ripemd160 (64 B)", t3 - t2, n)

    var t4 = perf_counter_ns()
    for _ in range(n):
        var d = sha256(data)
        data[0] = d[0]
    var t5 = perf_counter_ns()
    report("sha256 (64 B)", t5 - t4, n)

    var key = List[UInt8](length=32, fill=0x41)
    var t6 = perf_counter_ns()
    for _ in range(n):
        var d = hmac_sha512(key, data)
        data[0] = d[0]
    var t7 = perf_counter_ns()
    report("hmac_sha512", t7 - t6, n)

    var t8 = perf_counter_ns()
    for _ in range(n):
        var h = hash160_into(data)
        data[0] = h[0]
    var t9 = perf_counter_ns()
    report("hash160", t9 - t8, n)


def bench_seed() raises:
    print()
    print("seed derivation (the fixed setup cost, paid once)")
    var n = 20
    var t0 = perf_counter_ns()
    var acc: UInt8 = 0
    for _ in range(n):
        var s = mnemonic_to_seed(MNEMONIC, "")
        acc ^= s[0]
    var t1 = perf_counter_ns()
    report("bip39 mnemonic -> seed (2048 rounds)", t1 - t0, n)
    print("     (checksum", acc, "— printed so the loop cannot be deleted)")


def bench_derivation() raises:
    print()
    print("key derivation")
    var ctx = Secp256k1()
    var seed = mnemonic_to_seed(MNEMONIC, "")
    var master = ExtendedPrivkey.from_seed(seed)

    var n = 2000
    var t0 = perf_counter_ns()
    var cur = master.copy()
    for i in range(n):
        cur = derive_child(ctx, cur, UInt32(i))
    var t1 = perf_counter_ns()
    report("derive_child (full CKDpriv, chained)", t1 - t0, n)

    var ck = ChainKey.at_path(ctx, master, "m/84'/0'/0'/0")
    var t2 = perf_counter_ns()
    var acc: UInt64 = 0
    for i in range(n):
        var ks = ck.child_secret(UInt32(i))
        acc ^= ks[0].to_bytes()[0].cast[DType.uint64]()
    var t3 = perf_counter_ns()
    report("child_secret (the search's hot path)", t3 - t2, n)
    print("     (checksum", acc, ")")

    var t4 = perf_counter_ns()
    var acc2: UInt64 = 0
    for i in range(n):
        var ks = ck.child_secret(UInt32(i))
        var p = ctx.gen.mult(ks[0]).to_ge_var()
        acc2 ^= UInt64(serialize33_into(p)[1])
    var t5 = perf_counter_ns()
    report("  + k*G (public key)", t5 - t4, n)
    print("     (checksum", acc2, ")")


def bench_encoding() raises:
    print()
    print("address encoding, from a HASH160")
    var net = Network.mainnet()
    var hrp = Array[UInt8, HRP_LEN](uninitialized=True)
    var hb = net.hrp.as_bytes()
    for i in range(HRP_LEN):
        hrp[i] = hb[i]

    var h = hash160_into("seed".as_bytes())
    var buf = AddrBuf(fill=0)
    var n = 200000

    var t0 = perf_counter_ns()
    var acc: UInt8 = 0
    for _ in range(n):
        var k = p2wpkh_into(h, hrp, buf)
        acc ^= buf[k - 1]
        h[0] ^= acc
    var t1 = perf_counter_ns()
    report("p2wpkh (bech32, no allocation)", t1 - t0, n)

    var t2 = perf_counter_ns()
    for _ in range(n):
        var k = p2pkh_into(h, net.p2pkh, buf)
        acc ^= buf[k - 1]
        h[0] ^= acc
    var t3 = perf_counter_ns()
    report("p2pkh (base58check, no allocation)", t3 - t2, n)
    print("     (checksum", acc, ")")

    # The readable path, for contrast: same answer, one String per call.
    var ctx = Secp256k1()
    var pub = ctx.pubkey_create(List[UInt8](length=32, fill=0x11))
    var m = 50000
    var t4 = perf_counter_ns()
    var total = 0
    for _ in range(m):
        total += p2wpkh_address(pub[0], net).byte_length()
    var t5 = perf_counter_ns()
    report("p2wpkh via address.mojo (allocates a String)", t5 - t4, m)
    print("     (total length", total, ")")


def bench_search() raises:
    print()
    print("the whole vanity pipeline")
    var ctx = Secp256k1()
    var net = Network.mainnet()
    var seed = mnemonic_to_seed(MNEMONIC, "")
    var master = ExtendedPrivkey.from_seed(seed)
    var ck = ChainKey.at_path(ctx, master, "m/84'/0'/0'/0")

    # A target that hits often enough for the count to be a real function of
    # every candidate, so the loop cannot be optimized away.
    var target = VanityTarget("sky", AddrKind.P2WPKH, net)
    for n in materialize[[2000, 20000]]():
        var t0 = perf_counter_ns()
        var hits = count_matches_cpu(ctx, ck, target, net, 0, n)
        var t1 = perf_counter_ns()
        var secs = Float64(t1 - t0) / 1e9
        report("derive + hash + encode + match, per address", t1 - t0, n)
        print(
            "      ->",
            Int(Float64(n) / secs),
            "addresses/second on one core   (",
            hits,
            "hits )",
        )


def main() raises:
    print("mojo-bitcoin CPU benchmarks")
    print("===========================")
    print()
    bench_hashes()
    bench_seed()
    bench_derivation()
    bench_encoding()
    bench_search()
