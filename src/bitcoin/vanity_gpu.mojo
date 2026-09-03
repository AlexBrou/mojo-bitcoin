"""The vanity search as a single fused GPU kernel.

One thread does the entire pipeline for one derivation index:

    HMAC-SHA512 -> scalar add -> k*G -> field inversion -> HASH160 -> encode -> match

and writes back one byte. Nothing else crosses the bus. That is the point: the
alternative — computing `k*G` on the device and finishing on the host — has to
ship 96 bytes of Jacobian coordinates per candidate back, which for a million
candidates is 96 MB of traffic to produce at most a handful of hits.

Three things make the fused form affordable:

* **The HMAC key is constant for the whole batch.** The chain code never
  changes, so the host precomputes the two SHA-512 states that `ipad` and
  `opad` produce and uploads them. Each thread then does exactly two
  compressions instead of a full HMAC's four.
* **The message is one block.** 33 bytes of parent public key plus a 4-byte
  index is 37 bytes, which pads into a single SHA-512 block.
* **Everything downstream already compiles for the GPU.** `sha512.mojo`,
  `ripemd160.mojo` and `addrfast.mojo` were written to the GPU-safe rules —
  no intrinsics, no heap, nothing 128-bit — precisely so this file could reuse
  them rather than reimplement them. Those rules were set for Apple's Metal
  compiler, but turn out to be exactly what the NVIDIA/PTX backend wants too:
  the same source runs on both, no changes.

The one thing the host cannot avoid paying for is the inversion. Kernels in the
dependency deliberately never invert: they emit Jacobian points and let the
host finish the batch with one inversion for the whole set. Here each thread
inverts its own `z` by Fermat exponentiation, which costs roughly 40% on top of
`k*G`. That is the price of not moving the points off the device, and it is
worth it — see `bench/bench_gpu.mojo` for the measured trade.

**Variable time, for public data.** The kernel branches on secret-derived
values all over: `mul_gen` skips zero digits, the encoders branch on carries.
It is deriving addresses from a seed you already hold, on your own machine.
Do not repurpose it for anything where someone else can watch it run.
"""

from max.gpu.host import DeviceBuffer, DeviceContext
from std.gpu import global_idx

from sha256 import Backend

from secp256k1.api import Secp256k1
from secp256k1.ecmult import EcmultGenContext
from secp256k1.gpu import serialize_gen_table
from secp256k1.gpu32 import GEN_TABLE_WORDS, ScalarBits, mul_gen
from secp256k1.scalar import Scalar

from .addrfast import (
    ADDR_CAP,
    AddrBuf,
    AddrKind,
    HRP_LEN,
    Hash160,
    Pubkey33,
    contains,
    hash160_into,
    p2pkh_into,
    p2sh_p2wpkh_into,
    p2wpkh_into,
    starts_at,
)
from .address import Network, wif_encode
from .bip32 import ExtendedPrivkey
from .gpu_scalar import (
    add_mod_order,
    from_be_bytes,
    geq_order,
    is_zero,
    to_be_bytes,
)
from .sha512 import HmacSha512, compress as sha512_compress
from .sha512_constants import Block as Sha512Block, State as Sha512State
from .vanity import (
    ChainKey,
    MAX_NEEDLE,
    VanityHit,
    VanityTarget,
    address_of,
)

comptime Bytes = Pointer[UInt8, MutAnyOrigin]
comptime Words = Pointer[UInt32, MutAnyOrigin]

# ------------------------------------------------------------ params layout
#
# Everything the kernel needs that is not per-thread, packed into one byte
# buffer. Kept as bytes rather than a struct because a kernel argument has to
# be a plain pointer, and an explicit layout is easier to keep in step across
# the host/device boundary than a shared type would be.

comptime P_IPAD = 0  # 64: the SHA-512 state after absorbing the ipad block
comptime P_OPAD = 64  # 64: ditto for opad
comptime P_PUB33 = 128  # 33: parent public key, compressed
comptime P_SECRET = 161  # 32: parent secret, big-endian
comptime P_NEEDLE = 193  # 32: what to look for
comptime P_NEEDLE_LEN = 225
comptime P_KIND = 226
comptime P_PREFIX_ONLY = 227
comptime P_FOLD_CASE = 228
comptime P_SKIP = 229
comptime P_HRP = 230  # 2
comptime P_VERSION = 232  # the p2pkh or p2sh version byte
comptime PARAMS_LEN = 256


@always_inline
def _read_u64_be(p: Bytes, off: Int) -> UInt64:
    var v: UInt64 = 0
    for i in range(8):
        v = (v << 8) | UInt64(p[unsafe_offset=off + i])
    return v


@always_inline
def _load_state(p: Bytes, off: Int) -> Sha512State:
    var s = Sha512State(0)
    for i in range(8):
        s[i] = _read_u64_be(p, off + i * 8)
    return s


@always_inline
def _put_len(mut b: Sha512Block, bits: UInt64):
    """SHA-512's length field is 128 bits; the top 64 are always zero here."""
    for i in range(16):
        b[112 + i] = 0
    for i in range(8):
        b[120 + i] = UInt8((bits >> UInt64(56 - 8 * i)) & 0xFF)


@always_inline
def child_il(params: Bytes, index: UInt32) -> Array[UInt8, 32]:
    """The left half of HMAC-SHA512(chain code, parent pubkey || index).

    Two compressions: the host already folded the key into the `ipad` and
    `opad` states.
    """
    # Inner: absorb the 37-byte message on top of the ipad state.
    var blk = Sha512Block(fill=0)
    for i in range(33):
        blk[i] = params[unsafe_offset=P_PUB33 + i]
    for i in range(4):
        blk[33 + i] = UInt8((index >> UInt32(24 - 8 * i)) & 0xFF)
    blk[37] = 0x80
    for i in range(38, 112):
        blk[i] = 0
    _put_len(blk, UInt64((128 + 37) * 8))

    var inner = _load_state(params, P_IPAD)
    sha512_compress(inner, blk)

    # Outer: absorb the 64-byte inner digest on top of the opad state.
    var blk2 = Sha512Block(fill=0)
    for i in range(8):
        var w = inner[i]
        for j in range(8):
            blk2[i * 8 + j] = UInt8((w >> UInt64(56 - 8 * j)) & 0xFF)
    blk2[64] = 0x80
    for i in range(65, 112):
        blk2[i] = 0
    _put_len(blk2, UInt64((128 + 64) * 8))

    var outer = _load_state(params, P_OPAD)
    sha512_compress(outer, blk2)

    # IL is the first 32 bytes of the digest.
    var il = Array[UInt8, 32](uninitialized=True)
    for i in range(4):
        var w = outer[i]
        for j in range(8):
            il[i * 8 + j] = UInt8((w >> UInt64(56 - 8 * j)) & 0xFF)
    return il^


@always_inline
def encode_for(params: Bytes, h: Hash160, mut out: AddrBuf) -> Int:
    var kind = Int(params[unsafe_offset=P_KIND])
    if kind == AddrKind.P2WPKH:
        var hrp = Array[UInt8, HRP_LEN](uninitialized=True)
        for i in range(HRP_LEN):
            hrp[i] = params[unsafe_offset=P_HRP + i]
        return p2wpkh_into(h, hrp, out)
    var version = params[unsafe_offset=P_VERSION]
    if kind == AddrKind.P2SH_P2WPKH:
        return p2sh_p2wpkh_into[Backend.PORTABLE](h, version, out)
    return p2pkh_into[Backend.PORTABLE](h, version, out)


def kernel_vanity(
    table: Words,
    params: Bytes,
    flags: Bytes,
    start: Int64,
    n: Int64,
):
    """One candidate address per thread; writes 1 to `flags[i]` on a match."""
    var i = global_idx.x
    if Int64(i) >= n:
        return
    flags[unsafe_offset=i] = 0

    var index = UInt32(start + Int64(i))

    # BIP-32: reject IL >= n and a zero child key. Both are about 2^-127
    # likely and neither has ever been observed, but skipping the check would
    # make the GPU disagree with the CPU on exactly those indices.
    var il = from_be_bytes(child_il(params, index))
    if geq_order(il):
        return

    var parent = Array[UInt8, 32](uninitialized=True)
    for j in range(32):
        parent[j] = params[unsafe_offset=P_SECRET + j]
    var k = add_mod_order(il, from_be_bytes(parent))
    if is_zero(k):
        return

    var point = mul_gen(table, ScalarBits(k^)).to_ge()

    var pub = Pubkey33(uninitialized=True)
    pub[0] = 0x03 if point.y.is_odd() else 0x02
    var xb = point.x.to_bytes()
    for j in range(32):
        pub[1 + j] = xb[j]

    var h = hash160_into[Backend.PORTABLE](pub)
    var buf = AddrBuf(fill=0)
    var alen = encode_for(params, h, buf)

    var needle = Array[UInt8, MAX_NEEDLE](fill=0)
    for j in range(MAX_NEEDLE):
        needle[j] = params[unsafe_offset=P_NEEDLE + j]
    var nlen = Int(params[unsafe_offset=P_NEEDLE_LEN])
    var skip = Int(params[unsafe_offset=P_SKIP])
    var fold = params[unsafe_offset=P_FOLD_CASE] != 0

    var hit: Bool
    if params[unsafe_offset=P_PREFIX_ONLY] != 0:
        hit = starts_at(buf, alen, needle, nlen, skip, fold)
    else:
        hit = contains(buf, alen, needle, nlen, skip, fold)
    if hit:
        flags[unsafe_offset=i] = 1


# ----------------------------------------------------------------- the host


struct GpuVanity(Movable):
    """Holds the device and the generator table. Build one and reuse it.

    Uploading the comb table is the expensive part of setup, and the self-test
    in `__init__` is not optional — see below.
    """

    var dev: DeviceContext
    var table: DeviceBuffer[DType.uint32]
    var block_size: Int
    var chunk: Int
    var examined: Int
    """How many candidates the last `search` actually looked at.

    A search that stops early still finishes the chunk it is in, so this is
    almost never the `count` that was asked for. Reporting a rate against the
    requested count instead of this one overstates the GPU by however much of
    the last chunk went unused.
    """

    def __init__(out self, ctx: Secp256k1) raises:
        self.dev = DeviceContext()
        # Matches the dependency's measured choice for its secp256k1 kernels;
        # this one is strictly more register-hungry, so a larger block would
        # only lose occupancy. bench/bench_gpu.mojo re-measures it.
        self.block_size = 32
        # Candidates per launch. One flag byte each, so a chunk is 1 MB of
        # output; large enough to amortize the launch, small enough that a
        # search can stop early without having computed the whole range.
        self.chunk = 1 << 20
        self.examined = 0

        var words = serialize_gen_table(ctx.gen)
        var host = self.dev.enqueue_create_host_buffer[DType.uint32](
            GEN_TABLE_WORDS
        )
        self.dev.synchronize()
        for i in range(GEN_TABLE_WORDS):
            host[i] = words[i]
        self.table = self.dev.enqueue_create_buffer[DType.uint32](
            GEN_TABLE_WORDS
        )
        self.dev.enqueue_copy(dst_buf=self.table, src_buf=host)
        self.dev.synchronize()
        self._self_test(ctx)

    def device_name(mut self) raises -> String:
        return self.dev.name()

    def _self_test(mut self, ctx: Secp256k1) raises:
        """Known-answer check that the kernel actually ran and was correct.

        A zeroed output buffer is indistinguishable from "no address matched",
        which is the expected result almost every time — so a kernel that never
        ran, or ran but computed only zeros, looks exactly like a search that
        found nothing. Two backend-specific failure modes both produce that:
        Metal silently skips a launch whose configuration is too large for the
        device, leaving the buffer zeroed rather than raising; and the NVIDIA
        (PTX) backend miscompiles this arithmetic at -O1 and above, so every
        field multiply returns zero (build the GPU path at -O0 — see the note
        in NEXT.md / MOJO_ISSUE_gpu_fieldmul.md). This check rules both out.

        It derives a real chain key, computes index 7's address on the CPU, and
        requires the kernel to flag precisely that index.
        """
        var seed = List[UInt8](length=32, fill=0x2A)
        var master = ExtendedPrivkey.from_seed(seed)
        var ck = ChainKey(ctx, master, "m")
        var net = Network.mainnet()

        var addr = address_of(ctx.gen, ck, 7, AddrKind.P2WPKH, net)
        # Six characters from the middle: long enough that a stray match on
        # another index in 0..15 is very unlikely, short enough to be a real
        # substring test.
        var frag = String(addr[byte=12:18])
        var target = VanityTarget(frag, AddrKind.P2WPKH, net)

        var flags = self._run(ck, target, net, 0, 16)
        var found = -1
        var count = 0
        for i in range(16):
            if flags[i] != 0:
                count += 1
                found = i
        if count == 0:
            raise Error(
                "GPU self-test failed: the kernel flagged nothing, when index 7"
                " must match — it did not run, or ran but wrote only zeros. Two"
                " known causes: a launch configuration (block_size="
                + String(self.block_size)
                + ") too large for the device, which some backends skip"
                " silently; or the NVIDIA/PTX optimizer bug that zeros this"
                " arithmetic at -O1 and above — build the GPU path at -O0."
            )
        if found != 7 or count != 1:
            raise Error(
                "GPU self-test failed: expected exactly index 7 to match, got "
                + String(count)
                + " match(es), last at index "
                + String(found)
            )

    def _params(
        self, ck: ChainKey, target: VanityTarget, net: Network
    ) raises -> List[UInt8]:
        """Pack the batch-constant inputs, including the folded HMAC states."""
        var p = List[UInt8](length=PARAMS_LEN, fill=0)

        # The chain code only enters through these two states, which is what
        # reduces the kernel's HMAC to two compressions.
        var h = HmacSha512(ck.chain_code)
        for i in range(8):
            var iv = h.inner.s[i]
            var ov = h.outer.s[i]
            for j in range(8):
                p[P_IPAD + i * 8 + j] = UInt8((iv >> UInt64(56 - 8 * j)) & 0xFF)
                p[P_OPAD + i * 8 + j] = UInt8((ov >> UInt64(56 - 8 * j)) & 0xFF)

        for i in range(33):
            p[P_PUB33 + i] = ck.pub33[i]
        var sk = ck.secret.to_bytes()
        for i in range(32):
            p[P_SECRET + i] = sk[i]
        for i in range(MAX_NEEDLE):
            p[P_NEEDLE + i] = target.needle[i]

        p[P_NEEDLE_LEN] = UInt8(target.needle_len)
        p[P_KIND] = UInt8(target.kind)
        p[P_PREFIX_ONLY] = 1 if target.prefix_only else 0
        p[P_FOLD_CASE] = 1 if target.fold_case else 0
        p[P_SKIP] = UInt8(target.skip)
        var hb = net.hrp.as_bytes()
        for i in range(HRP_LEN):
            p[P_HRP + i] = hb[i]
        p[P_VERSION] = (
            net.p2sh if target.kind == AddrKind.P2SH_P2WPKH else net.p2pkh
        )
        return p^

    def _run(
        mut self,
        ck: ChainKey,
        target: VanityTarget,
        net: Network,
        start: UInt32,
        count: Int,
    ) raises -> List[UInt8]:
        """Launch one batch and return its flag bytes."""
        var params = self._params(ck, target, net)
        var hp = self.dev.enqueue_create_host_buffer[DType.uint8](PARAMS_LEN)
        self.dev.synchronize()
        for i in range(PARAMS_LEN):
            hp[i] = params[i]
        var dp = self.dev.enqueue_create_buffer[DType.uint8](PARAMS_LEN)
        self.dev.enqueue_copy(dst_buf=dp, src_buf=hp)

        var dflags = self.dev.enqueue_create_buffer[DType.uint8](count)
        # Pass the `DeviceBuffer`s themselves. Each is `DevicePassable` and
        # reaches the kernel as the same pointer type, but `unsafe_ptr()` drops
        # the link the lifetime checker uses across an asynchronous launch:
        # `dp` is last used here, so only the stream-ordered buffer release
        # kept it alive until the kernel ran.
        self.dev.enqueue_function[kernel_vanity](
            self.table,
            dp,
            dflags,
            Int64(Int(start)),
            Int64(count),
            grid_dim=(count + self.block_size - 1) // self.block_size,
            block_dim=self.block_size,
        )
        var hflags = self.dev.enqueue_create_host_buffer[DType.uint8](count)
        self.dev.enqueue_copy(dst_buf=hflags, src_buf=dflags)
        self.dev.synchronize()

        var out = List[UInt8](capacity=count)
        for i in range(count):
            out.append(hflags[i])
        return out^

    def search(
        mut self,
        ctx: Secp256k1,
        ck: ChainKey,
        target: VanityTarget,
        net: Network,
        start: UInt32 = 0,
        count: Int = 1 << 20,
        want: Int = 1,
    ) raises -> List[VanityHit]:
        """Walk `count` indices on the GPU and return the matches.

        Every flagged index is re-derived and re-encoded on the CPU before
        being reported. That costs one CPU derivation per hit — nothing, since
        hits are rare — and means a wrong answer from the kernel surfaces as a
        raised error here rather than as an address that does not exist.
        """
        var hits = List[VanityHit]()
        var done = 0
        self.examined = 0
        while done < count:
            var this = count - done
            if this > self.chunk:
                this = self.chunk
            var base = start + UInt32(done)
            var flags = self._run(ck, target, net, base, this)
            self.examined = done + this

            for i in range(this):
                if flags[i] == 0:
                    continue
                var index = base + UInt32(i)
                var ks = ck.child_secret(index)
                if not ks[1]:
                    raise Error(
                        "GPU flagged index "
                        + String(index)
                        + ", which the CPU says is not a valid child"
                    )
                var addr = address_of_checked(ctx, ck, index, target, net)
                hits.append(
                    VanityHit(
                        index,
                        addr,
                        wif_encode(ks[0].to_bytes(), net),
                        ck.path + "/" + String(index),
                    )
                )
                if len(hits) >= want:
                    return hits^
            done += this
        return hits^


def address_of_checked(
    ctx: Secp256k1,
    ck: ChainKey,
    index: UInt32,
    target: VanityTarget,
    net: Network,
) raises -> String:
    """Re-derive a flagged address on the CPU and confirm it really matches."""
    var addr = address_of(ctx.gen, ck, index, target.kind, net)
    var b = addr.as_bytes()
    var buf = AddrBuf(fill=0)
    for i in range(len(b)):
        buf[i] = b[i]

    var ok: Bool
    if target.prefix_only:
        ok = starts_at(
            buf,
            len(b),
            target.needle,
            target.needle_len,
            target.skip,
            target.fold_case,
        )
    else:
        ok = contains(
            buf,
            len(b),
            target.needle,
            target.needle_len,
            target.skip,
            target.fold_case,
        )
    if not ok:
        raise Error(
            "GPU flagged index "
            + String(index)
            + " ("
            + addr
            + ") but the CPU does not find '"
            + target.text()
            + "' in it"
        )
    return addr^


def count_matches_gpu(
    mut gpu: GpuVanity,
    ck: ChainKey,
    target: VanityTarget,
    net: Network,
    start: UInt32,
    count: Int,
) raises -> Int:
    """Walk a range on the GPU and return how many addresses matched.

    The counterpart to `count_matches_cpu`, doing the same work per candidate.
    The two must return the same number; `bench/bench_gpu.mojo` checks that
    before reporting any timing, because a speedup over a kernel that quietly
    did less would be worthless.
    """
    var found = 0
    var done = 0
    while done < count:
        var this = count - done
        if this > gpu.chunk:
            this = gpu.chunk
        var flags = gpu._run(ck, target, net, start + UInt32(done), this)
        for i in range(this):
            found += Int(flags[i])
        done += this
    return found
