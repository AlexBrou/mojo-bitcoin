"""Scalar arithmetic in 32-bit limbs, for use inside a GPU kernel.

The dependency's `ScalarBits` is read-only on purpose — its kernels only ever
walk the bits of a scalar the host already computed. The vanity kernel needs
more than that: it derives each child key itself, which means
`k = IL + parent (mod n)` has to happen per thread.

So this is the missing piece, written to the same rules as `gpu32.mojo`: eight
32-bit limbs, least significant first, matching `ScalarBits.d` so the result
can be handed straight to `mul_gen`. No 128-bit arithmetic — Metal rejects it,
and it is the portable choice for any GPU backend — and no heap.

Everything here is checked on the CPU against the dependency's `Scalar` in
`tests/test_gpu_scalar.mojo`, so a wrong answer from the kernel can never be
blamed on this.
"""

comptime Limbs = Array[UInt32, 8]

# n, the order of the group, as little-endian 32-bit limbs.
comptime N0: UInt32 = 0xD0364141
comptime N1: UInt32 = 0xBFD25E8C
comptime N2: UInt32 = 0xAF48A03B
comptime N3: UInt32 = 0xBAAEDCE6
comptime N4: UInt32 = 0xFFFFFFFE
comptime N5: UInt32 = 0xFFFFFFFF
comptime N6: UInt32 = 0xFFFFFFFF
comptime N7: UInt32 = 0xFFFFFFFF


@always_inline
def order_limb(i: Int) -> UInt32:
    """`n` limb by limb.

    A chain of comparisons rather than an indexed table: a module-scope
    `comptime` array cannot be indexed at runtime in Mojo, and materializing one
    per thread inside a kernel would be worse than eight branches the compiler
    folds away.
    """
    if i == 0:
        return N0
    if i == 1:
        return N1
    if i == 2:
        return N2
    if i == 3:
        return N3
    if i == 4:
        return N4
    if i == 5:
        return N5
    if i == 6:
        return N6
    return N7


@always_inline
def from_be_bytes(b: Array[UInt8, 32]) -> Limbs:
    """Parse 32 big-endian bytes into little-endian 32-bit limbs."""
    var d = Limbs(uninitialized=True)
    for i in range(8):
        var off = (7 - i) * 4
        d[i] = (
            (UInt32(b[off]) << 24)
            | (UInt32(b[off + 1]) << 16)
            | (UInt32(b[off + 2]) << 8)
            | UInt32(b[off + 3])
        )
    return d^


@always_inline
def to_be_bytes(d: Limbs) -> Array[UInt8, 32]:
    var b = Array[UInt8, 32](uninitialized=True)
    for i in range(8):
        var off = (7 - i) * 4
        b[off] = UInt8((d[i] >> 24) & 0xFF)
        b[off + 1] = UInt8((d[i] >> 16) & 0xFF)
        b[off + 2] = UInt8((d[i] >> 8) & 0xFF)
        b[off + 3] = UInt8(d[i] & 0xFF)
    return b^


@always_inline
def is_zero(d: Limbs) -> Bool:
    var acc: UInt32 = 0
    for i in range(8):
        acc |= d[i]
    return acc == 0


@always_inline
def geq_order(d: Limbs) -> Bool:
    """Whether `d >= n`, comparing from the most significant limb down.

    BIP-32 requires an IL of `n` or more to be rejected rather than reduced,
    so this is a real check and not an optimization.
    """
    for i in range(7, -1, -1):
        var o = order_limb(i)
        if d[i] < o:
            return False
        if d[i] > o:
            return True
    return True  # exactly equal to n


@always_inline
def reduce_once(d: Limbs) -> Limbs:
    """Bring a value below `n` with a single conditional subtraction.

    Correct only for inputs under `2n`, which is what a 256-bit hash is: any
    32-byte value is below 2^256, and `n` is greater than 2^255. Used to read a
    sighash as a scalar the way ECDSA does.

    Takes its argument borrowed and mutates a local copy. The `var d` form,
    which mutates the parameter in place, is miscompiled by Mojo 1.0.0 at -O1
    and above — the same source passes at -O0 — and returns silently corrupted
    limbs. Fixed in nightlies after 2026-08-17; see the note in CLAUDE.md and
    tools/mojo_optimizer_bug_repro.mojo. This shape, which `add_mod_order` has
    always used, is unaffected and costs nothing.
    """
    var out = d.copy()
    if geq_order(out):
        var borrow: UInt64 = 0
        for i in range(8):
            var t = UInt64(out[i]) - UInt64(order_limb(i)) - borrow
            out[i] = UInt32(t & 0xFFFFFFFF)
            borrow = (t >> 63) & 1
    return out^


@always_inline
def add_mod_order(a: Limbs, b: Limbs) -> Limbs:
    """`(a + b) mod n`, for `a` and `b` already below `n`.

    The sum is under `2n`, which is under `2^257`, so one conditional
    subtraction is enough. UInt64 carries are fine on the GPU — it is 128-bit
    integers that the Metal backend rejects, not 64-bit ones.
    """
    var sum = Limbs(uninitialized=True)
    var carry: UInt64 = 0
    for i in range(8):
        var t = UInt64(a[i]) + UInt64(b[i]) + carry
        sum[i] = UInt32(t & 0xFFFFFFFF)
        carry = t >> 32

    # Reduce if the addition overflowed 256 bits, or if the result reached n.
    if carry != 0 or geq_order(sum):
        var borrow: UInt64 = 0
        for i in range(8):
            var t = UInt64(sum[i]) - UInt64(order_limb(i)) - borrow
            sum[i] = UInt32(t & 0xFFFFFFFF)
            borrow = (t >> 63) & 1
    return sum^
