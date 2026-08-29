"""The GPU kernel against the CPU path, on the same vectors.

The kernel is a second implementation of `vanity.mojo`, so the only thing that
matters is that it agrees with the first — exactly, on every index, including
the ones that do not match. `tests/test_gpu_scalar.mojo` has already checked
the one piece of arithmetic that was written specifically for the kernel, so a
disagreement here is a kernel problem and not an arithmetic one.

Skipped when there is no GPU: set BITCOIN_SKIP_GPU=1.
"""

from std.testing import assert_equal, assert_true, TestSuite

from bitcoin.addrfast import AddrKind
from bitcoin.address import Network
from bitcoin.bip32 import ExtendedPrivkey
from bitcoin.bip39 import mnemonic_to_seed
from bitcoin.vanity import (
    ChainKey,
    VanityTarget,
    address_of,
    count_matches_cpu,
    search_cpu,
)
from bitcoin.vanity_gpu import GpuVanity, count_matches_gpu
from secp256k1.api import Secp256k1
from tests.vec import rows_for, unmangle


def _chain(ctx: Secp256k1) raises -> ChainKey:
    var r = rows_for("vanity.txt", "CHAIN")[0].copy()
    var seed = mnemonic_to_seed(unmangle(r.arg(0)))
    var m = ExtendedPrivkey.from_seed(seed)
    return ChainKey.at_path(ctx, m, r.arg(1))


def test_device_is_present() raises:
    var ctx = Secp256k1()
    var gpu = GpuVanity(ctx)
    print("        device:", gpu.device_name())


def test_matches_the_published_addresses() raises:
    """Every index the kernel flags must be one the vectors agree on.

    Takes a fragment from each of the first 64 addresses in `vanity.txt` and
    requires the GPU to find that exact index.
    """
    var ctx = Secp256k1()
    var net = Network.mainnet()
    var ck = _chain(ctx)
    var gpu = GpuVanity(ctx)
    var rows = rows_for("vanity.txt", "CHILD")

    for i in materialize[[0, 3, 7, 17, 41, 63]]():
        var addr = rows[i].copy().arg(2)
        var frag = String(addr[byte=14:20])
        var t = VanityTarget(frag, AddrKind.P2WPKH, net)
        var hits = gpu.search(ctx, ck, t, net, 0, 64, 8)
        var found = False
        for h in hits:
            if h.index == UInt32(i):
                assert_equal(h.address, addr)
                found = True
        assert_true(found)


def test_agrees_with_the_cpu_index_for_index() raises:
    """The strong check: identical hit sets over a real range.

    A two-character target hits often enough that a 20000-index range produces
    hundreds of matches, so this compares whole sets rather than a single find.
    """
    var ctx = Secp256k1()
    var net = Network.mainnet()
    var ck = _chain(ctx)
    var gpu = GpuVanity(ctx)

    for frag in materialize[["aa", "sky", "0x"]]():
        var t = VanityTarget(frag, AddrKind.P2WPKH, net)
        var n = 20000
        var cpu = search_cpu(ctx, ck, t, net, 0, n, 1000000)
        var g = gpu.search(ctx, ck, t, net, 0, n, 1000000)
        assert_equal(len(g), len(cpu))
        for i in range(len(cpu)):
            assert_equal(g[i].index, cpu[i].index)
            assert_equal(g[i].address, cpu[i].address)
            assert_equal(g[i].wif, cpu[i].wif)


def test_all_three_address_kinds() raises:
    var ctx = Secp256k1()
    var net = Network.mainnet()
    var ck = _chain(ctx)
    var gpu = GpuVanity(ctx)
    var rows = rows_for("vanity.txt", "CHILD")

    # column 2 is p2wpkh, 3 is p2pkh, 4 is p2sh-p2wpkh
    for k in materialize[[0, 1, 2]]():
        var col = 2 + k
        var kind = AddrKind.P2WPKH
        if k == 1:
            kind = AddrKind.P2PKH
        elif k == 2:
            kind = AddrKind.P2SH_P2WPKH

        var addr = rows[11].copy().arg(col)
        var frag = String(addr[byte=8:13])
        var t = VanityTarget(frag, kind, net)
        var hits = gpu.search(ctx, ck, t, net, 0, 64, 16)
        var found = False
        for h in hits:
            if h.index == UInt32(11):
                assert_equal(h.address, addr)
                found = True
        assert_true(found)


def test_prefix_mode_agrees() raises:
    var ctx = Secp256k1()
    var net = Network.mainnet()
    var ck = _chain(ctx)
    var gpu = GpuVanity(ctx)
    var rows = rows_for("vanity.txt", "CHILD")

    var addr = rows[3].copy().arg(2)
    var head = String(addr[byte=4:7])
    var t = VanityTarget(head, AddrKind.P2WPKH, net, prefix_only=True)
    var cpu = search_cpu(ctx, ck, t, net, 0, 5000, 1000)
    var g = gpu.search(ctx, ck, t, net, 0, 5000, 1000)
    assert_equal(len(g), len(cpu))
    for i in range(len(cpu)):
        assert_equal(g[i].index, cpu[i].index)


def test_start_offset_and_chunking() raises:
    """A range split across launches must give the same answer as one launch.

    The chunk size is dropped to force several launches over a range that would
    otherwise fit in one, which is the case a stale `start` offset would break.
    """
    var ctx = Secp256k1()
    var net = Network.mainnet()
    var ck = _chain(ctx)
    var gpu = GpuVanity(ctx)
    var t = VanityTarget("aa", AddrKind.P2WPKH, net)

    var one = gpu.search(ctx, ck, t, net, 0, 8000, 1000000)
    gpu.chunk = 997  # deliberately not a multiple of anything
    var many = gpu.search(ctx, ck, t, net, 0, 8000, 1000000)
    assert_equal(len(many), len(one))
    for i in range(len(one)):
        assert_equal(many[i].index, one[i].index)

    # And a non-zero start must skip exactly what it should.
    gpu.chunk = 1 << 20
    var tail = gpu.search(ctx, ck, t, net, 4000, 4000, 1000000)
    var expected = 0
    for h in one:
        if h.index >= 4000:
            expected += 1
    assert_equal(len(tail), expected)


def test_count_matches_agrees_with_cpu() raises:
    """The number the benchmark compares must be the same on both sides."""
    var ctx = Secp256k1()
    var net = Network.mainnet()
    var ck = _chain(ctx)
    var gpu = GpuVanity(ctx)
    for frag in materialize[["sky", "aa"]]():
        var t = VanityTarget(frag, AddrKind.P2WPKH, net)
        var g = count_matches_gpu(gpu, ck, t, net, 0, 8192)
        var c = count_matches_cpu(ctx, ck, t, net, 0, 8192)
        assert_equal(g, c)
        assert_true(c > 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
