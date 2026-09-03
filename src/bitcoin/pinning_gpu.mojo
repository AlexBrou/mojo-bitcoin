"""The pinning search as a fused GPU kernel.

One thread per `(sequence, locktime)` candidate, doing the whole chain:

    sighash (from the midstate) -> recover both keys -> RIPEMD160 -> DER test

and writing back one byte. As with the vanity kernel, the alternative would be
shipping a derived key per candidate back to the host, which at 2^46 candidates
is not a transfer anyone wants to do.

## A different route to the same answer

The kernel deliberately does not mirror the CPU. `pinning.mojo` computes
`u = r^-1 z` as a scalar multiplication and then `A + uG` on the generator
comb. Here there is no modular multiplication at all: the host builds a comb
table over `B = r^-1 G`, so the kernel computes `z*B` directly from the raw
sighash and never multiplies two scalars.

That is on purpose. Two implementations that share an algorithm agree when both
are wrong; two that reach the same point by different arithmetic do not. It
also means the kernel needs no `mulmod` — the routine whose carry propagation
the reference CUDA implementation had to fix after it produced false positives.

## Cost per candidate

Two or three SHA-256 blocks (thanks to the midstate), one comb multiplication
over `B`, two point additions, two field inversions, two RIPEMD-160 blocks and
two structural tests. The inversions are the expensive part after the comb;
batching the pair through one Montgomery inversion would save most of one, and
is the obvious next optimization.

Variable time, on public data — the transaction being ground is going to be
broadcast.
"""

from max.gpu.host import DeviceBuffer, DeviceContext
from std.gpu import global_idx

from sha256 import Backend
from sha256.constants import State as Sha256State

from secp256k1.api import Secp256k1
from secp256k1.gpu32 import (
    FeGpu,
    GeGpu,
    GEN_TABLE_WORDS,
    ScalarBits,
    mul_gen,
)

from .der import Candidate, PuzzleMode, matches
from .gpu_scalar import from_be_bytes, reduce_once
from .pinning import (
    PinningHit,
    PinningPuzzle,
    candidate_at,
    count_hits_cpu,
    puzzle_hash,
    search_cpu,
    serialize_comb_table,
)
from .ripemd160 import Ripemd160
from .sighash import (
    SighashPlan,
    TAIL_CAP,
    TxTemplate,
    encode_varint,
    put_u64_le,
    sighash_from_plan,
)

comptime Bytes = Pointer[UInt8, MutAnyOrigin]
comptime Words = Pointer[UInt32, MutAnyOrigin]

# ------------------------------------------------------------ params layout

comptime P_STATE = 0  # 32: SHA-256 midstate, 8 words big-endian
comptime P_BLOCKS = 32  # 4
comptime P_TAIL_LEN = 36  # 2
comptime P_SEQ_OFF = 38  # 2
comptime P_LT_OFF = 40  # 2
comptime P_MODE = 42  # 1
comptime P_BITS = 43  # 1
comptime P_BASE_LT = 44  # 4
comptime P_AX = 48  # 32
comptime P_AY = 80  # 32
comptime P_TAIL = 112  # TAIL_CAP
comptime PARAMS_LEN = P_TAIL + TAIL_CAP


@always_inline
def _u32_le(p: Bytes, off: Int) -> UInt32:
    return (
        UInt32(p[unsafe_offset=off])
        | (UInt32(p[unsafe_offset=off + 1]) << 8)
        | (UInt32(p[unsafe_offset=off + 2]) << 16)
        | (UInt32(p[unsafe_offset=off + 3]) << 24)
    )


@always_inline
def _u16_le(p: Bytes, off: Int) -> Int:
    return Int(p[unsafe_offset=off]) | (Int(p[unsafe_offset=off + 1]) << 8)


@always_inline
def _fe_at(p: Bytes, off: Int) -> FeGpu:
    var b = Array[UInt8, 32](uninitialized=True)
    for i in range(32):
        b[i] = p[unsafe_offset=off + i]
    return FeGpu.from_bytes(b)


@always_inline
def _puzzle_hash_gpu(q: GeGpu) -> Candidate:
    """RIPEMD160 of the compressed key — the bytes read as a DER signature."""
    var pub = Array[UInt8, 33](uninitialized=True)
    pub[0] = 0x03 if q.y.is_odd() else 0x02
    var xb = q.x.to_bytes()
    for i in range(32):
        pub[1 + i] = xb[i]
    var h = Ripemd160()
    h.write(pub)
    return h.digest()


def kernel_pinning(
    table: Words,
    params: Bytes,
    flags: Bytes,
    start: Int64,
    n: Int64,
):
    """One candidate per thread. Bit 0 of `flags[i]` is the recid-0 hit, bit 1
    the recid-1 hit."""
    var i = global_idx.x
    if Int64(i) >= n:
        return
    flags[unsafe_offset=i] = 0

    var blocks = Int(_u32_le(params, P_BLOCKS))
    var tail_len = _u16_le(params, P_TAIL_LEN)
    var seq_off = _u16_le(params, P_SEQ_OFF)
    var lt_off = _u16_le(params, P_LT_OFF)
    var mode = Int(params[unsafe_offset=P_MODE])
    var bits = Int(params[unsafe_offset=P_BITS])
    var base_lt = _u32_le(params, P_BASE_LT)

    var state = Sha256State(0)
    for j in range(8):
        var off = P_STATE + j * 4
        state[j] = (
            (UInt32(params[unsafe_offset=off]) << 24)
            | (UInt32(params[unsafe_offset=off + 1]) << 16)
            | (UInt32(params[unsafe_offset=off + 2]) << 8)
            | UInt32(params[unsafe_offset=off + 3])
        )

    var tail = Array[UInt8, TAIL_CAP](fill=0)
    for j in range(tail_len):
        tail[j] = params[unsafe_offset=P_TAIL + j]

    var c = start + Int64(i)
    var sequence = UInt32(c & 0xFFFFFFFF)
    var locktime = base_lt + UInt32((c >> 32) & 0xFFFFFFFF)

    var z = sighash_from_plan(
        state, blocks, tail, tail_len, seq_off, lt_off, sequence, locktime
    )

    # T = z*B, straight from the sighash: no scalar multiplication needed
    # because the table is built over B = r^-1 G rather than over G.
    var t = mul_gen(table, ScalarBits(reduce_once(from_be_bytes(z))))
    var neg_t = t.neg()

    var a = GeGpu(_fe_at(params, P_AX), _fe_at(params, P_AY), False)

    # Both recovered keys verify against the hardcoded signature, so both are
    # candidates: Q0 = A - T for R, Q1 = -A - T for -R.
    var out: UInt8 = 0
    if matches(_puzzle_hash_gpu(neg_t.add_ge(a).to_ge()), mode, bits):
        out |= 1
    if matches(_puzzle_hash_gpu(neg_t.add_ge(a.neg()).to_ge()), mode, bits):
        out |= 2
    flags[unsafe_offset=i] = out


# ----------------------------------------------------------------- the host


struct GpuPinning(Movable):
    """Device context plus the comb table over `B`. Build one and reuse it."""

    var dev: DeviceContext
    var table: DeviceBuffer[DType.uint32]
    var block_size: Int
    var chunk: Int
    var examined: Int
    """Candidates actually looked at by the last `search`, for honest rates."""
    var a_bytes: List[UInt8]
    """A.x then A.y, 64 bytes. All of the puzzle the kernel needs per launch;
    the rest of it lives in the comb table already on the device."""

    def __init__(out self, ctx: Secp256k1, puz: PinningPuzzle) raises:
        self.dev = DeviceContext()
        self.block_size = 32
        self.chunk = 1 << 20
        self.examined = 0

        var ax = puz.a_point.x
        var ay = puz.a_point.y
        ax.normalize()
        ay.normalize()
        self.a_bytes = ax.to_bytes()
        self.a_bytes += ay.to_bytes()

        var words = serialize_comb_table(puz.b_table)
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
        self._self_test(ctx, puz)

    def device_name(mut self) raises -> String:
        return self.dev.name()

    def _self_test(mut self, ctx: Secp256k1, puz: PinningPuzzle) raises:
        """Known-answer check that the kernel ran and agrees with the CPU.

        A zeroed output buffer is the ordinary outcome of this search (zero
        hits), so a kernel that never ran, or ran but computed only zeros, looks
        exactly like a search in progress. Both happen backend-specifically:
        Metal skips a launch it cannot host and leaves the buffer zeroed; and
        the NVIDIA (PTX) backend miscompiles this arithmetic at -O1 and above,
        so every candidate evaluates to zero (build the GPU path at -O0 — see
        MOJO_ISSUE_gpu_sighash.md and MOJO_ISSUE_gpu_fieldmul.md). The test
        therefore uses an easy predicate,
        where hits are common, and requires the GPU's flags to match the CPU's
        decision on every one of 4096 candidates.
        """
        var sc = List[UInt8](length=300, fill=0x51)
        var outs = List[UInt8]()
        encode_varint(1, outs)
        put_u64_le(1000, outs)
        encode_varint(2, outs)
        outs.append(0x6A)
        outs.append(0x51)
        var txid = List[UInt8](length=32, fill=0x77)
        var tmpl = TxTemplate(2, txid^, 0, sc^, outs^)
        var plan = SighashPlan(tmpl)

        # 8 leading zero bits: about one candidate in 256 hits, so 4096
        # candidates give ~32 -- enough that agreement is meaningful.
        var n = 4096
        var flags = self._run(plan, PuzzleMode.LEADING_ZEROS, 8, 0, n, 0)

        var gpu_hits = 0
        for i in range(n):
            gpu_hits += Int(flags[i] & 1) + Int((flags[i] >> 1) & 1)
        if gpu_hits == 0:
            raise Error(
                "GPU self-test failed: the kernel flagged nothing out of "
                + String(n)
                + " candidates at an easy target. Two known causes: a launch"
                " configuration (block_size="
                + String(self.block_size)
                + ") too large for the device, which some backends skip"
                " silently; or the NVIDIA/PTX optimizer bug that zeros this"
                " arithmetic at -O1 and above — build the GPU path at -O0."
            )

        var cpu_hits = count_hits_cpu(
            ctx, puz, plan, PuzzleMode.LEADING_ZEROS, 8, 0, n, 0
        )
        if gpu_hits != cpu_hits:
            raise Error(
                "GPU self-test failed: the kernel found "
                + String(gpu_hits)
                + " hits where the CPU finds "
                + String(cpu_hits)
            )

    def _params(
        self, plan: SighashPlan, mode: Int, bits: Int, base_locktime: UInt32
    ) raises -> List[UInt8]:
        var p = List[UInt8](length=PARAMS_LEN, fill=0)

        for j in range(8):
            var v = plan.state[j]
            for k in range(4):
                p[P_STATE + j * 4 + k] = UInt8((v >> UInt32(24 - 8 * k)) & 0xFF)

        for k in range(4):
            p[P_BLOCKS + k] = UInt8((plan.blocks >> (8 * k)) & 0xFF)
            p[P_BASE_LT + k] = UInt8((Int(base_locktime) >> (8 * k)) & 0xFF)
        for k in range(2):
            p[P_TAIL_LEN + k] = UInt8((plan.tail_len >> (8 * k)) & 0xFF)
            p[P_SEQ_OFF + k] = UInt8((plan.seq_off >> (8 * k)) & 0xFF)
            p[P_LT_OFF + k] = UInt8((plan.lt_off >> (8 * k)) & 0xFF)
        p[P_MODE] = UInt8(mode)
        p[P_BITS] = UInt8(bits)

        for k in range(64):
            p[P_AX + k] = self.a_bytes[k]

        for k in range(plan.tail_len):
            p[P_TAIL + k] = plan.tail[k]
        return p^

    def _run(
        mut self,
        plan: SighashPlan,
        mode: Int,
        bits: Int,
        start: UInt64,
        count: Int,
        base_locktime: UInt32,
    ) raises -> List[UInt8]:
        """Launch one batch and bring back its flag bytes."""
        var params = self._params(plan, mode, bits, base_locktime)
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
        self.dev.enqueue_function[kernel_pinning](
            self.table,
            dp,
            dflags,
            Int64(start),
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
        puz: PinningPuzzle,
        plan: SighashPlan,
        mode: Int,
        bits: Int,
        start: UInt64,
        count: Int,
        base_locktime: UInt32 = 0,
        want: Int = 1,
    ) raises -> List[PinningHit]:
        """Grind on the GPU; re-derive every hit on the CPU before reporting.

        One CPU derivation per hit is nothing, and it means a kernel fault
        surfaces as an error here rather than as a transaction that does not
        actually satisfy the script.
        """
        var hits = List[PinningHit]()
        var done = 0
        self.examined = 0
        while done < count:
            var this = count - done
            if this > self.chunk:
                this = self.chunk
            var base = start + UInt64(done)
            var flags = self._run(plan, mode, bits, base, this, base_locktime)
            self.examined = done + this

            for i in range(this):
                if flags[i] == 0:
                    continue
                var sl = candidate_at(base, i, base_locktime)
                var verified = search_cpu(
                    ctx,
                    puz,
                    plan,
                    mode,
                    bits,
                    base + UInt64(i),
                    1,
                    base_locktime,
                    2,
                )
                if len(verified) == 0:
                    raise Error(
                        "the GPU flagged sequence "
                        + String(sl[0])
                        + " / locktime "
                        + String(sl[1])
                        + ", which the CPU does not find a hit for"
                    )
                for h in verified:
                    hits.append(h.copy())
                    if len(hits) >= want:
                        return hits^
            done += this
        return hits^


def count_hits_gpu(
    mut gpu: GpuPinning,
    plan: SighashPlan,
    mode: Int,
    bits: Int,
    start: UInt64,
    count: Int,
    base_locktime: UInt32 = 0,
) raises -> Int:
    """Grind a range on the GPU and return the number of hits.

    The benchmark's GPU side. `count_hits_cpu` must return the same number for
    the same range, and `bench/bench_pinning.mojo` refuses to report a timing
    until it does.
    """
    var found = 0
    var done = 0
    while done < count:
        var this = count - done
        if this > gpu.chunk:
            this = gpu.chunk
        var flags = gpu._run(
            plan, mode, bits, start + UInt64(done), this, base_locktime
        )
        for i in range(this):
            found += Int(flags[i] & 1) + Int((flags[i] >> 1) & 1)
        done += this
    return found
