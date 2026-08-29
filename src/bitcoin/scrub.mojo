"""Explicitly wipe values from memory.

Same reasoning as the scrub module in mojo-sha256: a plain `x = 0` on a value
nothing reads again is a dead store and the optimizer will delete it, so these
write through a volatile store the compiler must emit. `tools/check_scrub.sh`
checks that at the assembly level.

Defence in depth only. It does not protect a secret while it is in use — it
shortens how long a copy of a seed or a private key lingers in a page that
later gets swapped or dumped.
"""


@always_inline
def scrub_u8(mut x: UInt8):
    Pointer(to=x).unsafe_store[volatile=True](0, UInt8(0))


@always_inline
def scrub_u32(mut x: UInt32):
    Pointer(to=x).unsafe_store[volatile=True](0, UInt32(0))


@always_inline
def scrub_u64(mut x: UInt64):
    Pointer(to=x).unsafe_store[volatile=True](0, UInt64(0))


@always_inline
def scrub_state512(mut s: SIMD[DType.uint64, 8]):
    """Wipe a SHA-512 state vector.

    SIMD lanes are not individually addressable, so this reaches the underlying
    words through a bitcast of the vector's address — the same trick
    mojo-sha256's `scrub_state` uses for its 32-bit state.
    """
    var p = Pointer(to=s).unsafe_bitcast[UInt64]()
    for i in range(8):
        p.unsafe_store[volatile=True](i, UInt64(0))


def scrub_list(mut b: List[UInt8]):
    """Wipe a heap buffer in place. The length is left alone."""
    var p = b.unsafe_ptr()
    for i in range(len(b)):
        p.unsafe_store[volatile=True](i, UInt8(0))
