"""QSB transaction pinning: the hash-to-signature proof of work.

Given a locking script that hardcodes an ECDSA signature `sig_nonce = (r, s)`,
the spender must supply a public key that verifies against it. Because `(r, s)`
are fixed, that key is not chosen — it is *determined* by the transaction's
sighash, via ordinary ECDSA public key recovery. Nothing secret is involved;
anyone can compute it.

The script then takes `OP_RIPEMD160` of that key and requires the 20 bytes to
parse as a DER signature — a 2^-46.4 event. So spending means grinding
`(sequence, locktime)` until the derived key happens to hash to valid DER, and
*changing* the transaction afterwards means redoing that work. A quantum
adversary who recovers the private key with Shor still faces a RIPEMD-160
pre-image problem to redirect the funds, and Shor does not help there.

## Why this is cheap per candidate

Recovery is normally a two-point multiplication. With `(r, s)` fixed it
collapses:

    Q = r^-1 (sR - zG) = A - z*B,   A = (r^-1 s) R,   B = r^-1 G

Both `A` and `B` are constants of the puzzle. So a candidate costs one
fixed-base multiplication plus one point addition — the same shape the vanity
kernel already runs.

The CPU and GPU paths take deliberately *different* routes to that result:

* CPU multiplies `r^-1 * z` as a scalar and uses the generator comb, `A + uG`;
* the GPU builds a comb table over `B` and computes `z*B` directly, so it needs
  no modular multiplication in the kernel at all.

They must still agree exactly. That is a far stronger check than two copies of
the same algorithm, and it sidesteps the GPU `mulmod` carry bug the reference
implementation had to fix.

## Two keys per sighash

ECDSA recovery yields two candidate keys for a given `(r, s, z)` — one for `R`
and one for `-R` — and *both* satisfy `OP_CHECKSIG`. Verification computes
`(z/s)G + (r/s)Q` and compares only the x-coordinate, which `R` and `-R` share.
So each sighash gives two shots at the puzzle:

    Q0 = A - T,   Q1 = -A - T,   T = z*B

for one multiplication and two additions. The searcher checks both.
"""

from sha256 import Backend

from secp256k1.api import Secp256k1
from secp256k1.ecdsa import Signature
from secp256k1.ecmult import EcmultGenContext
from secp256k1.field import Fe
from secp256k1.group import Ge, Gej, set_all_gej_var
from secp256k1.gpu32 import GEN_BLOCKS, GEN_ENTRIES, GEN_WINDOW
from secp256k1.scalar import Scalar

from .addrfast import serialize33_into
from .der import Candidate, PuzzleMode, matches
from .ripemd160 import ripemd160
from .sighash import SighashPlan, Sighash, sighash_of


struct PinningPuzzle(Movable):
    """The constants derived once from the hardcoded signature."""

    var r: Scalar
    var s: Scalar
    var rn: Scalar
    """r^-1, so the CPU path can form u = r^-1 z."""
    var a_point: Ge
    """A = (r^-1 s) R."""
    var b_point: Ge
    """B = r^-1 G, the base the GPU comb is built over."""
    var b_table: List[Ge]
    """Comb table over B: `b_table[b * 16 + j] == j * 16^b * B`."""

    def __init__(out self, ctx: Secp256k1, sig: Signature) raises:
        if sig.r.is_zero() or sig.s.is_zero():
            raise Error("the hardcoded signature has a zero r or s")

        # R is the curve point whose x-coordinate is r. Only about half of all
        # scalars are valid x-coordinates, so not every (r, s) can be used.
        var fx = Fe.from_bytes_mod(sig.r.to_bytes())
        var xres = Ge.set_xo_var(fx, False)  # even y; the odd one is -R
        if not xres[1]:
            raise Error(
                "r is not the x-coordinate of any curve point, so no key can"
                " be recovered from this signature"
            )

        self.r = sig.r
        self.s = sig.s
        self.rn = sig.r.inverse_var()

        var a = ctx.pubkey_tweak_mul(xres[0], (self.rn * sig.s).to_bytes())
        if not a[1]:
            raise Error("could not derive A = (r^-1 s) R")
        self.a_point = a[0]

        var b = ctx.gen.mult(self.rn).to_ge_var()
        self.b_point = b
        self.b_table = build_comb_table(b)


def build_comb_table(base: Ge) -> List[Ge]:
    """A comb table over an arbitrary base, laid out as the kernel expects.

    `EcmultGenContext` builds exactly this for G and nothing else, so this is
    the same construction with the base swapped. Entry `b * 16 + j` is
    `j * 16^b * base`, and `gpu32.mul_gen` reads it directly.

    One batch inversion converts the whole table to affine at the end, which is
    what makes building it cost a few thousand field operations rather than a
    thousand inversions.
    """
    var jac = List[Gej](capacity=GEN_BLOCKS * GEN_ENTRIES)
    var b = Gej.from_ge(base)
    for _ in range(GEN_BLOCKS):
        var acc = Gej.infinity_point()
        for _ in range(GEN_ENTRIES):
            jac.append(acc)
            acc = acc.add_var(b)
        for _ in range(GEN_WINDOW):
            b = b.double()
    return set_all_gej_var(jac)


def serialize_comb_table(table: List[Ge]) -> List[UInt32]:
    """Flatten to the little-endian 32-bit limb layout `load_ge` reads."""
    var out = List[UInt32](capacity=len(table) * 16)
    for i in range(len(table)):
        var e = table[i]
        if e.infinity:
            for _ in range(16):
                out.append(0)
        else:
            _fe_words(e.x, out)
            _fe_words(e.y, out)
    return out^


def _fe_words(a: Fe, mut out: List[UInt32]):
    var t = a
    t.normalize()
    var b = t.to_bytes()
    for i in range(8):
        var base = 28 - 4 * i
        out.append(
            (UInt32(b[base]) << 24)
            | (UInt32(b[base + 1]) << 16)
            | (UInt32(b[base + 2]) << 8)
            | UInt32(b[base + 3])
        )


# --------------------------------------------------------------- CPU search


@always_inline
def derive_keys(
    gen: EcmultGenContext, puz: PinningPuzzle, z: Sighash
) -> Tuple[Ge, Ge]:
    """The two public keys recoverable from `(r, s)` and this sighash."""
    var zs = Scalar.from_bytes(z)[0]
    var t = gen.mult(puz.rn * zs)  # T = (r^-1 z) G
    var neg_t = t.neg()
    var q0 = neg_t.add_ge(puz.a_point).to_ge_var()  # A - T
    var q1 = neg_t.add_ge(puz.a_point.neg()).to_ge_var()  # -A - T
    return (q0, q1)


@always_inline
def puzzle_hash(q: Ge) -> Candidate:
    """RIPEMD160 of the compressed key — the 20 bytes read as a signature."""
    return ripemd160(serialize33_into(q))


@fieldwise_init
struct PinningHit(Copyable, Movable):
    var sequence: UInt32
    var locktime: UInt32
    var recid: Int
    """0 for the even-y R, 1 for the odd-y one; both verify."""
    var pubkey: List[UInt8]
    var puzzle_sig: List[UInt8]
    """The RIPEMD-160 output, which is the DER signature the script consumes."""
    var sighash: List[UInt8]


@always_inline
def candidate_at(
    start: UInt64, i: Int, base_locktime: UInt32
) -> Tuple[UInt32, UInt32]:
    """Map a linear candidate number onto `(sequence, locktime)`.

    The low 32 bits sweep sequence and the high bits advance locktime, so a
    batch is a contiguous range and the two search spaces compose into one
    64-bit index.
    """
    var c = start + UInt64(i)
    return (
        UInt32(c & 0xFFFFFFFF),
        base_locktime + UInt32((c >> 32) & 0xFFFFFFFF),
    )


def search_cpu(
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
    """Grind `count` candidates on one core."""
    var hits = List[PinningHit]()
    for i in range(count):
        var sl = candidate_at(start, i, base_locktime)
        var z = sighash_of(plan, sl[0], sl[1])
        var qs = derive_keys(ctx.gen, puz, z)

        for recid in range(2):
            var q = qs[0] if recid == 0 else qs[1]
            var h = puzzle_hash(q)
            if not matches(h, mode, bits):
                continue
            hits.append(
                PinningHit(
                    sl[0],
                    sl[1],
                    recid,
                    q.serialize33(),
                    _to_list(h),
                    _to_list32(z),
                )
            )
            if len(hits) >= want:
                return hits^
    return hits^


def count_hits_cpu(
    ctx: Secp256k1,
    puz: PinningPuzzle,
    plan: SighashPlan,
    mode: Int,
    bits: Int,
    start: UInt64,
    count: Int,
    base_locktime: UInt32 = 0,
) raises -> Int:
    """Grind a range and return the number of hits.

    The benchmark's CPU side, and the value both implementations must agree on
    before any timing is worth reporting.
    """
    var found = 0
    for i in range(count):
        var sl = candidate_at(start, i, base_locktime)
        var z = sighash_of(plan, sl[0], sl[1])
        var qs = derive_keys(ctx.gen, puz, z)
        if matches(puzzle_hash(qs[0]), mode, bits):
            found += 1
        if matches(puzzle_hash(qs[1]), mode, bits):
            found += 1
    return found


def _to_list(a: Candidate) -> List[UInt8]:
    var out = List[UInt8](capacity=20)
    for i in range(20):
        out.append(a[i])
    return out^


def _to_list32(a: Sighash) -> List[UInt8]:
    var out = List[UInt8](capacity=32)
    for i in range(32):
        out.append(a[i])
    return out^
