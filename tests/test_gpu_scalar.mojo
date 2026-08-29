"""The kernel's scalar arithmetic, checked on the CPU.

This is the discipline `gpu32.mojo` follows in the dependency: the second
implementation is verified against the first on the CPU, so that when it later
runs inside a kernel, an arithmetic mistake has already been ruled out and a
wrong answer can only be a kernel problem.

The oracle is the dependency's own `Scalar`, which is itself checked against
libsecp256k1's vectors.
"""

from std.testing import assert_equal, assert_false, assert_true, TestSuite

from bitcoin.gpu_scalar import (
    add_mod_order,
    from_be_bytes,
    geq_order,
    is_zero,
    reduce_once,
    to_be_bytes,
)
from bitcoin.rng import random_bytes
from secp256k1.scalar import Scalar
from secp256k1.util import bytes_to_hex, hex_to_bytes

comptime ORDER_HEX = (
    "fffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141"
)


def _arr(b: List[UInt8]) -> Array[UInt8, 32]:
    var a = Array[UInt8, 32](fill=0)
    for i in range(32):
        a[i] = b[i]
    return a^


def test_roundtrip() raises:
    for _ in range(64):
        var b = random_bytes(32)
        assert_equal(
            bytes_to_hex(to_be_bytes(from_be_bytes(_arr(b)))), bytes_to_hex(b)
        )


def test_is_zero() raises:
    var z = List[UInt8](length=32, fill=0)
    assert_true(is_zero(from_be_bytes(_arr(z))))
    z[31] = 1
    assert_false(is_zero(from_be_bytes(_arr(z))))


def test_geq_order() raises:
    """The boundary cases around n, where an off-by-one would live."""
    var n = hex_to_bytes(ORDER_HEX)
    assert_true(geq_order(from_be_bytes(_arr(n))))  # exactly n

    var below = hex_to_bytes(ORDER_HEX)
    below[31] -= 1
    assert_false(geq_order(from_be_bytes(_arr(below))))  # n - 1

    var above = hex_to_bytes(ORDER_HEX)
    above[31] += 1
    assert_true(geq_order(from_be_bytes(_arr(above))))  # n + 1

    var maxv = List[UInt8](length=32, fill=0xFF)
    assert_true(geq_order(from_be_bytes(_arr(maxv))))
    var zero = List[UInt8](length=32, fill=0)
    assert_false(geq_order(from_be_bytes(_arr(zero))))

    # And it must agree with the dependency's own overflow flag on random input.
    for _ in range(512):
        var b = random_bytes(32)
        var s = Scalar.from_bytes(b)
        assert_equal(geq_order(from_be_bytes(_arr(b))), s[1])


def test_add_matches_scalar() raises:
    """Random additions against the dependency's Scalar."""
    for _ in range(512):
        var ab = random_bytes(32)
        var bb = random_bytes(32)
        var sa = Scalar.from_bytes(ab)
        var sb = Scalar.from_bytes(bb)
        if sa[1] or sb[1]:
            continue  # both inputs must be reduced, as the kernel guarantees
        var want = sa[0] + sb[0]
        var got = add_mod_order(
            from_be_bytes(_arr(ab)), from_be_bytes(_arr(bb))
        )
        assert_equal(
            bytes_to_hex(to_be_bytes(got)), bytes_to_hex(want.to_bytes())
        )


def test_add_edge_cases() raises:
    """Sums that land exactly on n, just under it, and past 2^256."""
    var n = hex_to_bytes(ORDER_HEX)

    var n_minus_1 = hex_to_bytes(ORDER_HEX)
    n_minus_1[31] -= 1
    var one = List[UInt8](length=32, fill=0)
    one[31] = 1
    var zero = List[UInt8](length=32, fill=0)

    # (n-1) + 1 == n == 0 mod n
    var r = add_mod_order(
        from_be_bytes(_arr(n_minus_1)), from_be_bytes(_arr(one))
    )
    assert_true(is_zero(r))

    # (n-1) + (n-1) == n-2
    var n_minus_2 = hex_to_bytes(ORDER_HEX)
    n_minus_2[31] -= 2
    var r2 = add_mod_order(
        from_be_bytes(_arr(n_minus_1)), from_be_bytes(_arr(n_minus_1))
    )
    assert_equal(bytes_to_hex(to_be_bytes(r2)), bytes_to_hex(n_minus_2))

    # x + 0 == x
    var x = random_bytes(32)
    var sx = Scalar.from_bytes(x)
    if not sx[1]:
        var r3 = add_mod_order(
            from_be_bytes(_arr(x)), from_be_bytes(_arr(zero))
        )
        assert_equal(bytes_to_hex(to_be_bytes(r3)), bytes_to_hex(x))


def test_reduce_once_matches_scalar() raises:
    """Reading 32 bytes as a scalar must match the dependency's reduction.

    This is how the pinning kernel turns a sighash into a scalar, so a
    disagreement here would put the GPU on a different curve point than the CPU
    for exactly the inputs that overflow n -- about one in 2^128, which is to
    say never in a test unless the test forces it.
    """
    for _ in range(512):
        var b = random_bytes(32)
        var want = Scalar.from_bytes(b)[0]
        var got = reduce_once(from_be_bytes(_arr(b)))
        assert_equal(
            bytes_to_hex(to_be_bytes(got)), bytes_to_hex(want.to_bytes())
        )

    # Force the overflow branch: values at and just above n.
    var n = hex_to_bytes(ORDER_HEX)
    assert_true(is_zero(reduce_once(from_be_bytes(_arr(n)))))

    var over = hex_to_bytes(ORDER_HEX)
    over[31] += 1
    var r = reduce_once(from_be_bytes(_arr(over)))
    assert_equal(
        bytes_to_hex(to_be_bytes(r)),
        bytes_to_hex(Scalar.from_bytes(over)[0].to_bytes()),
    )

    var maxv = List[UInt8](length=32, fill=0xFF)
    var rm = reduce_once(from_be_bytes(_arr(maxv)))
    assert_false(geq_order(rm))
    assert_equal(
        bytes_to_hex(to_be_bytes(rm)),
        bytes_to_hex(Scalar.from_bytes(maxv)[0].to_bytes()),
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
