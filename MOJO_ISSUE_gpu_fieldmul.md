# NVIDIA/PTX miscompiles a 32-bit-limb modular multiply at -O1+ (regression)

On the NVIDIA (PTX) GPU backend, a 256-bit modular multiply implemented in
32-bit limbs returns **zero** at optimization levels `-O1` and above (**the
default is `-O3`**), and the correct product at `-O0`. There is no diagnostic.
The CPU backend is correct at every level, and **stable Mojo 1.0.0 is correct on
the GPU at `-O3`** — so this is a **regression** introduced in the nightly.

## Environment

* **Reproduces:** Mojo `1.1.0.dev2026083005` (`ffc874b9`) / `max 26.6.0.dev2026083005`
* **Does NOT reproduce:** Mojo `1.0.0` (`ed45d567`) / `max 26.5.0`
* NVIDIA GeForce RTX 3070, driver `595.71.05`, CUDA 13.2, Linux x86_64
* **Does NOT reproduce:** Apple M5 Pro / Metal, macOS, on *either* toolchain
  (`1.0.0` and `1.1.0.dev2026083005`) at every optimization level

## Behavior

| backend | -O0 | -O1 | -O2 | -O3 (default) |
|---|:--:|:--:|:--:|:--:|
| CPU | ok | ok | ok | ok |
| **NVIDIA/PTX, 1.1.0.dev2026083005** | **ok** | **wrong** | n/m | **wrong** |
| NVIDIA/PTX, 1.0.0 | ok | ok | n/m | ok |
| Apple/Metal, 1.1.0.dev2026083005 | ok | ok | ok | ok |
| Apple/Metal, 1.0.0 | ok | n/m | n/m | ok |

**The bug is specific to the NVIDIA/PTX backend.** The Metal rows are the same
reproducer, unmodified, on an Apple M5 Pro — see "Backend scope" below.

## Reproducer

Self-contained (only `max.gpu.host` and `std.gpu`). One thread per `i` computes
`(i+2) * 3` through the multiply-and-reduce path and writes the low byte.

```mojo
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
    var prod = (
        FeGpu.from_int(UInt32(Int(i)) + 2) * FeGpu.from_int(3)
    ).to_bytes()
    dst[unsafe_offset = Int(i)] = prod[31]  # expect (i+2)*3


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
```

Run:

```
$ mojo run -O0 repro.mojo
device: NVIDIA GeForce RTX 3070
i= 0  got= 6  expect= 6
i= 1  got= 9  expect= 9
i= 2  got= 12  expect= 12
i= 3  got= 15  expect= 15
OK

$ mojo run -O3 repro.mojo        # -O3 is the default
device: NVIDIA GeForce RTX 3070
i= 0  got= 0  expect= 6
i= 1  got= 0  expect= 9
i= 2  got= 0  expect= 12
i= 3  got= 0  expect= 15
MISCOMPILED: 4 of 4 wrong (rebuild at -O0)
```

## Backend scope

The reproducer above does **not** miscompile on the Apple/Metal backend, at any
optimization level, on either toolchain. Checked on an Apple M5 Pro:

* this file's reproducer verbatim, `-O0` / `-O1` / `-O2` / `-O3`, on
  `1.1.0.dev2026083005` (the same nightly that fails on PTX) and on `1.0.0`;
* a wider stress of the same multiply — 65,536 random operand pairs, one
  product per thread, every result compared against the identical `FeGpu` code
  run on the host. Zero mismatches at `-O0` and `-O3`, and **zero all-zero
  results**, which is this bug's signature;
* the project this was found in, whose GPU kernels run this multiply about a
  million times per launch and cross-check against a CPU implementation — 14
  GPU tests, all passing at the default `-O3` on Metal.

A negative on a second backend is weaker evidence than a positive: the
reproducer was minimized against PTX's optimizer, so Metal declining to trip on
it does not prove Metal's pipeline is free of the same class of bug. But it does
place this instance in the PTX backend rather than in a target-independent pass.

## Notes

* Narrowing: replacing `_reduce512` with a trivial version (copy the low 8
  limbs, no `_acc_add`, no `_cond_sub_p`) makes the multiply correct at `-O3`.
  The trigger is inside `_reduce512` — the combination of the `mut`-`Array`
  accumulator helper `_acc_add` (an `Array` mutated through a `mut` parameter, in
  a loop) and the by-value `_cond_sub_p` calls. Everything is register/stack
  only: no heap, no 128-bit integers, no intrinsics.
* The wrong result of the full multiply is `2^256 - p`, i.e. the reduction ran
  as if its accumulator were zero.
* Same signature as the CPU miscompilation in modular#6759
  ("TrivialRegisterPassable struct corrupted when passed by value across a
  function-call boundary"), which was fixed for the CPU; the PTX backend still
  has it.

## Workaround

Build the GPU code at `-O0`.
