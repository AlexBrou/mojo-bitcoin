"""GPU against CPU on the same vanity search.

Run with:  ./tools/mojo.sh run bench/bench_gpu.mojo

Both sides run `count_matches_*`, which do identical work per candidate and
return how many addresses matched. That return value is the point: the two
implementations must agree on it before any timing is reported. A speedup over
a kernel that quietly did less work would be worthless, and this is the cheapest
way to rule it out — the dependency's notes are full of benchmarks that turned
out to be comparing different things.

Three targets, chosen to span the difficulty range:

    sky     3 characters, about     910 addresses per hit
    alex    4 characters, about  29,959 addresses per hit
    peach   5 characters, about 986,895 addresses per hit
"""

from std.time import perf_counter_ns

from bitcoin.addrfast import AddrKind
from bitcoin.address import Network
from bitcoin.bip32 import ExtendedPrivkey
from bitcoin.bip39 import mnemonic_to_seed
from bitcoin.vanity import ChainKey, VanityTarget, count_matches_cpu, search_cpu
from bitcoin.vanity_gpu import GpuVanity, count_matches_gpu
from secp256k1.api import Secp256k1

comptime MNEMONIC = (
    "abandon abandon abandon abandon abandon abandon abandon abandon abandon"
    " abandon abandon about"
)
comptime CHAIN = "m/84'/0'/0'/0"


def rate(n: Int, ns: Int) -> Float64:
    return Float64(n) / (Float64(ns) / 1e9)


def dec(v: Float64, places: Int) -> String:
    """Fixed-point formatting.

    Written out because `Int(x) / 100` is integer division in Mojo, which
    silently turned every rate in an earlier version of this file into "1M/s".
    """
    var scale = 1
    for _ in range(places):
        scale *= 10
    var scaled = Int(v * Float64(scale) + 0.5)
    var whole = scaled // scale
    var frac = scaled - whole * scale
    var fs = String(frac)
    while fs.byte_length() < places:
        fs = "0" + fs
    return String(whole) + "." + fs


def fmt_rate(r: Float64) -> String:
    if r >= 1e6:
        return dec(r / 1e6, 2) + " M/s"
    return dec(r / 1e3, 1) + " k/s"


def pad(s: String, width: Int) -> String:
    var out = String(s)
    while out.byte_length() < width:
        out += " "
    return out^


def bench_throughput(
    ctx: Secp256k1, mut gpu: GpuVanity, ck: ChainKey, net: Network
) raises:
    print("throughput: derive + k*G + hash160 + encode + match, per address")
    print()
    print("   batch    CPU (1 core)    GPU             speedup    hits")
    print("  ---------------------------------------------------------")

    var target = VanityTarget("sky", AddrKind.P2WPKH, net)

    for n in materialize[[16384, 65536, 262144, 1048576]]():
        var t0 = perf_counter_ns()
        var chits = count_matches_cpu(ctx, ck, target, net, 0, n)
        var t1 = perf_counter_ns()

        var t2 = perf_counter_ns()
        var ghits = count_matches_gpu(gpu, ck, target, net, 0, n)
        var t3 = perf_counter_ns()

        if chits != ghits:
            raise Error(
                "CPU and GPU disagree at n="
                + String(n)
                + ": "
                + String(chits)
                + " vs "
                + String(ghits)
                + " — the timings below would be meaningless"
            )

        var crate = rate(n, t1 - t0)
        var grate = rate(n, t3 - t2)
        print(
            "  "
            + pad(String(n), 9)
            + pad(fmt_rate(crate), 16)
            + pad(fmt_rate(grate), 16)
            + pad(dec(grate / crate, 1) + "x", 11)
            + String(chits)
        )
    print()


def bench_block_size(mut gpu: GpuVanity, ck: ChainKey, net: Network) raises:
    """Measured, not guessed — the same discipline the dependency applies.

    Above some width Metal declines to run the kernel at all and leaves the
    output zeroed, so a size that reports zero hits where others report many is
    not fast, it is broken. The launch is checked against a known count.
    """
    print("GPU block size (1,048,576 candidates each)")
    print()
    var target = VanityTarget("sky", AddrKind.P2WPKH, net)
    var n = 1 << 20
    var expected = -1
    var original = gpu.block_size

    for bs in materialize[[16, 32, 64, 128, 256]]():
        gpu.block_size = bs
        var t0 = perf_counter_ns()
        var hits = count_matches_gpu(gpu, ck, target, net, 0, n)
        var t1 = perf_counter_ns()
        if expected < 0:
            expected = hits
        var note = String("")
        if hits != expected:
            note = (
                "  <- WRONG ("
                + String(hits)
                + " hits, expected "
                + String(expected)
                + ")"
            )
        print(
            "   block_dim "
            + pad(String(bs), 5)
            + fmt_rate(rate(n, t1 - t0))
            + note
        )
    gpu.block_size = original
    print()


def bench_targets(
    ctx: Secp256k1, mut gpu: GpuVanity, ck: ChainKey, net: Network
) raises:
    """The practical question: search a fixed range for each target.

    Both sides walk exactly the same indices, so the hit counts must agree.
    The range for each target is about one expected hit's worth of work, which
    is what someone actually running this would do.
    """
    var targets = ["sky", "alex", "peach"]
    var ranges = [1 << 16, 1 << 18, 1 << 21]

    for t in range(3):
        var name = targets[t]
        var n = ranges[t]
        var target = VanityTarget(name, AddrKind.P2WPKH, net)

        print("searching", n, 'addresses for "' + name + '"')
        print(
            "   expected about",
            Int(target.expected_attempts()),
            "addresses per hit",
        )

        var t0 = perf_counter_ns()
        var chits = count_matches_cpu(ctx, ck, target, net, 0, n)
        var t1 = perf_counter_ns()

        var t2 = perf_counter_ns()
        var ghits = count_matches_gpu(gpu, ck, target, net, 0, n)
        var t3 = perf_counter_ns()

        if chits != ghits:
            raise Error("CPU and GPU disagree on '" + name + "'")

        var csecs = Float64(t1 - t0) / 1e9
        var gsecs = Float64(t3 - t2) / 1e9
        print(
            "   CPU: "
            + pad(dec(csecs, 2) + " s", 10)
            + fmt_rate(rate(n, t1 - t0))
        )
        print(
            "   GPU: "
            + pad(dec(gsecs, 2) + " s", 10)
            + fmt_rate(rate(n, t3 - t2))
        )
        print(
            "   speedup: "
            + dec(csecs / gsecs, 1)
            + "x"
            + "   found "
            + String(chits)
            + " matching addresses"
        )

        # Show the first one, so the numbers are attached to a real result.
        var found = search_cpu(ctx, ck, target, net, 0, n, 1)
        if len(found) > 0:
            print("   first  :", found[0].address, " at", found[0].path)
        print()


def main() raises:
    print("mojo-bitcoin: GPU vs CPU vanity search")
    print("======================================")
    print()

    var ctx = Secp256k1()
    var net = Network.mainnet()
    var seed = mnemonic_to_seed(MNEMONIC, "")
    var master = ExtendedPrivkey.from_seed(seed)
    var ck = ChainKey.at_path(ctx, master, CHAIN)
    master.clear()

    var t0 = perf_counter_ns()
    var gpu = GpuVanity(ctx)
    var t1 = perf_counter_ns()

    print("device :", gpu.device_name())
    print("chain  :", CHAIN + "/i")
    print(
        "setup  :",
        String(Int(Float64(t1 - t0) / 1e6)) + "ms",
        "(uploading the comb table and running the self-test)",
    )
    print()

    bench_throughput(ctx, gpu, ck, net)
    bench_block_size(gpu, ck, net)
    bench_targets(ctx, gpu, ck, net)
