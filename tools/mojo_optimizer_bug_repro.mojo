"""Reproduction of a Mojo 1.0.0 optimizer bug that this project worked around.

A `var` (owned) parameter mutated in place and returned with `^` comes back
silently corrupted. The same source is correct at -O0 and wrong at -O1 and
above, which is what makes it a miscompilation rather than undefined behaviour
in the code below:

    mojo build -O0 -o a tools/mojo_optimizer_bug_repro.mojo && ./a   # passes
    mojo build -O1 -o b tools/mojo_optimizer_bug_repro.mojo && ./b   # fails

Reproduces on Mojo 1.0.0 (release, built 2026-08-09). Does NOT reproduce on
1.1.0.dev2026082905, so it is fixed upstream — almost certainly by
modular/modular#6759 ("TrivialRegisterPassable struct corrupted when passed by
value across a function-call boundary"), closed 2026-08-17, which has the same
signature of silent by-value corruption across a call boundary.

Every ingredient below is load-bearing; removing any one makes it evaporate:

  * `reduce_once` takes `var d` and mutates it in place, rather than borrowing
    and copying;
  * the mutation sits inside the `if geq_order(d)` guard;
  * the subtraction is a real borrow-propagating loop, not a constant store;
  * the input arrives through a byte round-trip (`from_be_bytes(order_bytes())`)
    rather than being built directly;
  * the call happens inside a `TestSuite` test, not in `main`.

The workaround, which `gpu_scalar.mojo` uses, is to take the argument borrowed
and mutate a local copy.
"""
from std.testing import assert_true, TestSuite

comptime Limbs = Array[UInt32, 8]


@always_inline
def order_limb(i: Int) -> UInt32:
    if i == 0:
        return 0xD0364141
    if i == 1:
        return 0xBFD25E8C
    if i == 2:
        return 0xAF48A03B
    if i == 3:
        return 0xBAAEDCE6
    if i == 4:
        return 0xFFFFFFFE
    return 0xFFFFFFFF


@always_inline
def geq_order(d: Limbs) -> Bool:
    for i in range(7, -1, -1):
        var o = order_limb(i)
        if d[i] < o:
            return False
        if d[i] > o:
            return True
    return True


@always_inline
def is_zero(d: Limbs) -> Bool:
    var acc: UInt32 = 0
    for i in range(8):
        acc |= d[i]
    return acc == 0


@always_inline
def reduce_once(var d: Limbs) -> Limbs:
    if geq_order(d):
        var borrow: UInt64 = 0
        for i in range(8):
            var t = UInt64(d[i]) - UInt64(order_limb(i)) - borrow
            d[i] = UInt32(t & 0xFFFFFFFF)
            borrow = (t >> 63) & 1
    return d^


@always_inline
def from_be_bytes(b: Array[UInt8, 32]) -> Limbs:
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


def order_bytes() -> Array[UInt8, 32]:
    var a = Array[UInt8, 32](fill=0)
    var d = Limbs(uninitialized=True)
    for i in range(8):
        d[i] = order_limb(i)
    for i in range(8):
        var off = (7 - i) * 4
        a[off] = UInt8((d[i] >> 24) & 0xFF)
        a[off + 1] = UInt8((d[i] >> 16) & 0xFF)
        a[off + 2] = UInt8((d[i] >> 8) & 0xFF)
        a[off + 3] = UInt8(d[i] & 0xFF)
    return a^


def test_reduce() raises:
    # n - n == 0, so is_zero must be True.
    assert_true(is_zero(reduce_once(from_be_bytes(order_bytes()))))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
