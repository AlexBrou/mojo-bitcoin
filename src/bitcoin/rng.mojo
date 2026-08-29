"""Randomness from the operating system, and nothing else.

This is the module that decides whether a wallet generated here is safe. Every
other file can be checked against a test vector; this one cannot, because
correct output is *unpredictable* output. So it is deliberately small and does
only one thing: ask the kernel.

`getentropy(2)` is the interface, and it is the same call on macOS, the BSDs
and glibc-based Linux. It draws from the kernel CSPRNG, blocks until that pool
is initialized, and cannot fail for a reason a caller could paper over. There
is no userspace PRNG anywhere in this file, seeded or otherwise.

Two things are explicitly NOT used:

* `std.random` — a Mersenne-style generator for simulations. Predictable from
  its output, and seeded from the clock. Using it to pick BIP-39 entropy is the
  classic way to produce a wallet that someone else can also derive.
* Any "mix in the time / the pid / the address of a stack variable" scheme.
  These add no entropy the kernel does not already have and only make the
  result harder to reason about.

If the kernel call fails, this raises. It never falls back to something weaker,
because a silent downgrade is exactly the failure that costs a user their coins.
"""

from std.ffi import external_call

from .scrub import scrub_list

# getentropy(2) refuses more than 256 bytes in one call, on every platform that
# implements it. Larger requests are split rather than rejected.
comptime _MAX_PER_CALL = 256


def random_bytes(n: Int) raises -> List[UInt8]:
    """`n` bytes from the kernel CSPRNG.

    Raises if the kernel says no. There is no fallback path on purpose.
    """
    if n < 0:
        raise Error("cannot ask for a negative number of random bytes")
    var out = List[UInt8](length=n, fill=0)
    if n == 0:
        return out^

    var done = 0
    while done < n:
        var chunk = n - done
        if chunk > _MAX_PER_CALL:
            chunk = _MAX_PER_CALL
        var rc = external_call["getentropy", Int32](
            out.unsafe_ptr().unsafe_offset(done), chunk
        )
        if rc != 0:
            raise Error(
                "getentropy() failed; refusing to generate key material from"
                " anything weaker"
            )
        done += chunk

    # A zeroed buffer is what a silently failing syscall stub leaves behind.
    # The odds of the kernel legitimately returning 32 zero bytes are 2^-256,
    # so treating it as a fault costs nothing and catches a real failure mode.
    if n >= 8 and _all_zero(out):
        scrub_list(out)
        raise Error(
            "getentropy() returned all zeros, which is not plausible output;"
            " treating it as a failure"
        )
    return out^


def _all_zero(b: Span[UInt8, _]) -> Bool:
    var acc: UInt8 = 0
    for i in range(len(b)):
        acc |= b[i]
    return acc == 0


def random_below(bound: Int) raises -> Int:
    """A uniform integer in [0, bound), by rejection sampling.

    Used only by the tests and by tooling. Rejection rather than modulo: taking
    a 64-bit value mod `bound` skews the low values, which is invisible in
    casual use and is a real bias.
    """
    if bound <= 0:
        raise Error("bound must be positive")
    if bound == 1:
        return 0

    # The largest multiple of `bound` that fits in 64 bits; anything at or
    # above it would land in the short final interval, so it is redrawn.
    var limit = (0xFFFFFFFFFFFFFFFF // UInt64(bound)) * UInt64(bound)
    while True:
        var b = random_bytes(8)
        var v: UInt64 = 0
        for i in range(8):
            v = (v << 8) | UInt64(b[i])
        if v < limit:
            return Int(v % UInt64(bound))
