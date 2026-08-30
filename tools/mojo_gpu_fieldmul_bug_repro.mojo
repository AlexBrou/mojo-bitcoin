"""Self-contained reproduction of a Mojo NVIDIA/PTX optimizer miscompilation.

Runs a 256-bit field multiply (secp256k1's p) on the GPU, one thread per
element, through the exact 32-bit-limb code path this project uses in its
kernels (extracted verbatim from the dependency's `gpu32.mojo`: schoolbook
multiply -> `_reduce512` -> `_acc_add`/`_cond_sub_p`). `(i+2) * 3` should come
back as `(i+2)*3`.

    mojo run -O0 tools/mojo_gpu_fieldmul_bug_repro.mojo    # 6 9 12 15  (correct)
    mojo run -O3 tools/mojo_gpu_fieldmul_bug_repro.mojo    # 0 0 0 0    (WRONG)

Observed on Mojo 1.1.0.dev2026083005 (max 26.6.0.dev2026083005), NVIDIA RTX
3070, driver 595.71.05, CUDA 13.2, Linux x86_64.

Discriminators (see MOJO_ISSUE_gpu_fieldmul.md; the related SHA-256 sighash
miscompile is MOJO_ISSUE_gpu_sighash.md):

* -O0 is correct; -O1 and above (the default is -O3) return zero.
* The identical source is correct on the CPU at every -O level.
* The identical source is correct on the GPU on stable Mojo 1.0.0 at -O3, so
  this is a regression, not long-standing.
* The zero is not "no output": at -O3 the multiply's `_reduce512` returns 0,
  which for this library means every elliptic-curve operation collapses to the
  point at infinity and every fused kernel writes an all-zero result -- which,
  for a search kernel, is indistinguishable from "found nothing".

A trivially simpler reduction (copy the low 8 limbs, no `_acc_add`, no
`_cond_sub_p`) does NOT reproduce, so the trigger is inside `_reduce512`: the
combination of the `mut`-array accumulator helper `_acc_add` and the
conditional subtraction, at -O1+. This resembles the CPU-side by-value/by-ref
corruption across a call boundary that Modular fixed earlier in the 1.1 line
(modular#6759); this is the still-present GPU/PTX cousin.
"""

from max.gpu.host import DeviceContext
from std.gpu import global_idx

comptime Bytes = Pointer[UInt8, MutAnyOrigin]

# p = 2^256 - 2^32 - 977, little-endian 32-bit limbs
comptime P0: UInt32 = 0xFFFFFC2F
comptime P1: UInt32 = 0xFFFFFFFE
comptime RED_LOW: UInt64 = 977


@always_inline
def _lo32(v: UInt64) -> UInt32:
    return UInt32(v & 0xFFFFFFFF)


struct FeGpu(Copyable, ImplicitlyCopyable, Movable):
    var n: Array[UInt32, 8]

    def __init__(out self, var n: Array[UInt32, 8]):
        self.n = n^

    def __init__(out self, *, copy: Self):
        self.n = copy.n.copy()

    def __init__(out self, *, deinit move: Self):
        self.n = move.n^

    @staticmethod
    def from_int(v: UInt32) -> FeGpu:
        var a = Array[UInt32, 8](fill=0)
        a[0] = v
        return FeGpu(a^)

    @staticmethod
    def modulus() -> FeGpu:
        var a = Array[UInt32, 8](fill=0xFFFFFFFF)
        a[0] = P0
        a[1] = P1
        return FeGpu(a^)

    def to_bytes(self) -> Array[UInt8, 32]:
        var out = Array[UInt8, 32](fill=0)
        for i in range(8):
            var base = 28 - 4 * i
            out[base] = UInt8(self.n[i] >> 24)
            out[base + 1] = UInt8((self.n[i] >> 16) & 0xFF)
            out[base + 2] = UInt8((self.n[i] >> 8) & 0xFF)
            out[base + 3] = UInt8(self.n[i] & 0xFF)
        return out^

    def __mul__(self, b: FeGpu) -> FeGpu:
        var l = Array[UInt32, 16](fill=0)
        for i in range(8):
            var carry = UInt64(0)
            for j in range(8):
                var v = (
                    UInt64(self.n[i]) * UInt64(b.n[j])
                    + UInt64(l[i + j])
                    + carry
                )
                l[i + j] = _lo32(v)
                carry = v >> 32
            l[i + 8] = _lo32(carry)
        return _reduce512(l)


@always_inline
def _acc_add(mut r: Array[UInt32, 10], pos: Int, value: UInt64):
    var carry = value
    var j = pos
    while j < 10 and carry != 0:
        var v = UInt64(r[j]) + (carry & 0xFFFFFFFF)
        r[j] = _lo32(v)
        carry = (carry >> 32) + (v >> 32)
        j += 1


@always_inline
def _cond_sub_p(a: FeGpu) -> FeGpu:
    var m = FeGpu.modulus()
    var r = Array[UInt32, 8](fill=0)
    var borrow = Int64(0)
    for i in range(8):
        var v = Int64(a.n[i]) - Int64(m.n[i]) - borrow
        r[i] = UInt32(UInt64(v) & 0xFFFFFFFF)
        borrow = 1 if v < 0 else 0
    if borrow != 0:
        return a
    return FeGpu(r^)


def _reduce512(l: Array[UInt32, 16]) -> FeGpu:
    var r = Array[UInt32, 10](fill=0)
    for i in range(8):
        r[i] = l[i]
    for j in range(8):
        _acc_add(r, j, UInt64(l[8 + j]) * RED_LOW)
        _acc_add(r, j + 1, UInt64(l[8 + j]))
    for _ in range(3):
        var h = UInt64(r[8]) | (UInt64(r[9]) << 32)
        if h == 0:
            break
        r[8] = 0
        r[9] = 0
        _acc_add(r, 0, h * RED_LOW)
        _acc_add(r, 1, h)
    var out = Array[UInt32, 8](fill=0)
    for i in range(8):
        out[i] = r[i]
    var f = FeGpu(out^)
    return _cond_sub_p(_cond_sub_p(f))


def kmain(dst: Bytes, n: Int64):
    var i = global_idx.x
    if Int64(i) >= n:
        return
    # (i+2) * 3, computed through the real field-multiply path.
    var prod = (
        FeGpu.from_int(UInt32(Int(i)) + 2) * FeGpu.from_int(3)
    ).to_bytes()
    dst[unsafe_offset = Int(i)] = prod[31]  # low byte; expect (i+2)*3


def main() raises:
    var dev = DeviceContext()
    print("device:", dev.name())
    var nn = 4
    var d = dev.enqueue_create_buffer[DType.uint8](nn)
    dev.enqueue_function[kmain](
        d.unsafe_ptr(), Int64(nn), grid_dim=1, block_dim=32
    )
    var h = dev.enqueue_create_host_buffer[DType.uint8](nn)
    dev.enqueue_copy(dst_buf=h, src_buf=d)
    dev.synchronize()
    var bad = 0
    for i in range(nn):
        var want = (i + 2) * 3
        print("i=", i, " got=", Int(h[i]), " expect=", want)
        if Int(h[i]) != want:
            bad += 1
    if bad != 0:
        print("MISCOMPILED:", bad, "of", nn, "wrong (rebuild at -O0)")
    else:
        print("OK")
