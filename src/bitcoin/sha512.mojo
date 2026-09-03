"""SHA-512, HMAC-SHA512 and PBKDF2-HMAC-SHA512.

BIP-32 and BIP-39 both need SHA-512 and mojo-sha256 only goes to 256, so this
is the missing half:

* BIP-39 turns a mnemonic into a seed with PBKDF2-HMAC-SHA512, 2048 rounds;
* BIP-32 derives every child key with one HMAC-SHA512.

The compression function is written to the same rules as the portable SHA-256
in mojo-sha256 — no intrinsics, no heap, nothing 128-bit — so the identical
code compiles into a GPU kernel. `vanity_gpu.mojo` depends on that.
"""

from std.bit import byte_swap

from .scrub import scrub_state512, scrub_u8, scrub_list
from .sha512_constants import (
    BLOCK_SIZE,
    Block,
    DIGEST_SIZE,
    Digest,
    K,
    State,
    initial_state,
)


@always_inline
def _rotr(x: UInt64, n: UInt64) -> UInt64:
    return (x >> n) | (x << (64 - n))


def compress(mut state: State, block: Block):
    """Absorb one 128-byte block into `state`.

    Fully unrolled over a 16-word rolling schedule, for the reason the SHA-256
    port documents: an 80-word schedule in a runtime loop spills the working
    variables out of registers and measures several times slower.

    The load is a bulk read plus an explicit `byte_swap` rather than
    `from_bytes[big_endian=True]`, because that flag is silently ignored on the
    Metal backend. The explicit swap is correct on any backend, so this same
    code runs unchanged on NVIDIA/PTX.
    """
    var wv = byte_swap(SIMD[DType.uint64, 16].from_bytes(block))
    var w = Array[UInt64, 16](uninitialized=True)
    comptime for i in range(16):
        w[i] = wv[i]

    var a = state[0]
    var b = state[1]
    var c = state[2]
    var d = state[3]
    var e = state[4]
    var f = state[5]
    var g = state[6]
    var h = state[7]

    comptime for i in range(80):
        comptime j = i & 15
        comptime if i >= 16:
            comptime j1 = (j + 1) & 15
            comptime j9 = (j + 9) & 15
            comptime j14 = (j + 14) & 15
            var s0 = _rotr(w[j1], 1) ^ _rotr(w[j1], 8) ^ (w[j1] >> 7)
            var s1 = _rotr(w[j14], 19) ^ _rotr(w[j14], 61) ^ (w[j14] >> 6)
            w[j] = w[j] + s0 + w[j9] + s1

        comptime ki = K[i]
        var t1 = (
            h
            + (_rotr(e, 14) ^ _rotr(e, 18) ^ _rotr(e, 41))
            + ((e & f) ^ (~e & g))
            + ki
            + w[j]
        )
        var t2 = (_rotr(a, 28) ^ _rotr(a, 34) ^ _rotr(a, 39)) + (
            (a & b) ^ (a & c) ^ (b & c)
        )
        h = g
        g = f
        f = e
        e = d + t1
        d = c
        c = b
        b = a
        a = t1 + t2

    state[0] += a
    state[1] += b
    state[2] += c
    state[3] += d
    state[4] += e
    state[5] += f
    state[6] += g
    state[7] += h


struct Sha512(Copyable):
    """Streaming SHA-512.

    ```mojo
    var h = Sha512()
    h.write(first)
    h.write(second)
    var d = h.digest()          # Array[UInt8, 64], no allocation
    ```

    Single-use, like `Sha256`: `digest()` applies the padding, so writing again
    afterwards is meaningless.
    """

    var s: State
    var buf: Block
    var buf_len: Int
    var total: UInt64

    def __init__(out self):
        self.s = initial_state()
        # Left uninitialized, deliberately, and it is measured rather than
        # assumed: `Block(fill=0)` costs about 4% on `sha512()` of a 64-byte
        # message (287 ns -> 298 ns). The optimizer cannot drop the fill here
        # because `write()` copies a runtime-length span, so it cannot prove
        # every byte is overwritten.
        #
        # The invariant that makes this safe: `compress()` runs only on a full
        # 128-byte block, which is either filled by `write()` or completed by
        # the padding in `_finish()`. No byte is read before it is written.
        # The one caveat is that `Sha512` is `Copyable`, so copying a
        # partly-filled hasher also copies bytes the caller never wrote; the
        # digest never depends on them, and `clear()` wipes the whole buffer.
        self.buf = Block(uninitialized=True)
        self.buf_len = 0
        self.total = 0

    def write(mut self, data: Span[UInt8, _]):
        """Absorb more input. Any number of calls, any sizes."""
        var n = len(data)
        self.total += UInt64(n)
        var i = 0

        if self.buf_len != 0 and n != 0:
            var take = BLOCK_SIZE - self.buf_len
            if take > n:
                take = n
            Span(self.buf)[self.buf_len : self.buf_len + take].copy_from(
                data[0:take]
            )
            self.buf_len += take
            i = take
            if self.buf_len == BLOCK_SIZE:
                compress(self.s, self.buf)
                self.buf_len = 0

        while n - i >= BLOCK_SIZE:
            Span(self.buf).copy_from(data[i : i + BLOCK_SIZE])
            compress(self.s, self.buf)
            i += BLOCK_SIZE

        var rest = n - i
        if rest != 0:
            Span(self.buf)[self.buf_len : self.buf_len + rest].copy_from(
                data[i : i + rest]
            )
            self.buf_len += rest

    def _finish(mut self):
        """FIPS 180-4 section 5.1.2: append 0x80, pad with zeros, then the
        length in bits as a 128-bit big-endian value.

        The top 64 bits of that length are always zero here — `total` is a
        UInt64 of bytes, so the count cannot reach 2^61 bytes.
        """
        var bits = self.total * 8
        self.buf[self.buf_len] = 0x80
        self.buf_len += 1

        if self.buf_len > 112:
            while self.buf_len < BLOCK_SIZE:
                self.buf[self.buf_len] = 0
                self.buf_len += 1
            compress(self.s, self.buf)
            self.buf_len = 0

        while self.buf_len < 112:
            self.buf[self.buf_len] = 0
            self.buf_len += 1
        for i in range(8):
            self.buf[112 + i] = 0
        for i in range(8):
            self.buf[120 + i] = UInt8((bits >> UInt64(56 - 8 * i)) & 0xFF)
        compress(self.s, self.buf)
        self.buf_len = 0

    def digest(mut self) -> Digest:
        """The 64-byte digest, without touching the heap."""
        self._finish()
        var out = Digest(uninitialized=True)
        # `unsafe_ptr()`, not `Pointer(to=out[0])`: the latter addresses one
        # byte and this store covers all 64. `alignment=1` because a
        # `Array[UInt8, N]` is 1-byte aligned, while the store would otherwise
        # promise `align_of[UInt64]()` == 8.
        out.unsafe_ptr().unsafe_bitcast[UInt64]().unsafe_store[
            width=8, alignment=1
        ](byte_swap(self.s))
        return out^

    def hexdigest(mut self) -> String:
        return _hex(self.digest())

    def clear(mut self):
        """Wipe the state and the block buffer.

        The buffer matters as much as the state: it holds the tail of whatever
        was hashed, which under HMAC is key material.

        This wipes to zero rather than resetting to the initial state, so a
        cleared hasher is finished, not reusable. Build a new one.
        """
        scrub_state512(self.s)
        for i in range(BLOCK_SIZE):
            scrub_u8(self.buf[i])
        self.buf_len = 0
        self.total = 0


def sha512(data: Span[UInt8, _]) -> Digest:
    """One-shot SHA-512."""
    var h = Sha512()
    h.write(data)
    return h.digest()


# ------------------------------------------------------------------- hmac


struct HmacSha512(Copyable):
    """HMAC-SHA512, per RFC 2104.

    ```mojo
    var h = HmacSha512(key)
    h.write(message)
    var tag = h.digest()
    ```
    """

    var inner: Sha512
    var outer: Sha512

    def __init__(out self, key: Span[UInt8, _]):
        # RFC 2104: keys longer than the block size are hashed first, shorter
        # ones are zero-padded.
        var rkey = Array[UInt8, BLOCK_SIZE](fill=0)
        if len(key) > BLOCK_SIZE:
            var kd = sha512(key)
            for i in range(DIGEST_SIZE):
                rkey[i] = kd[i]
        else:
            for i in range(len(key)):
                rkey[i] = key[i]

        var ipad = Array[UInt8, BLOCK_SIZE](fill=0)
        var opad = Array[UInt8, BLOCK_SIZE](fill=0)
        for i in range(BLOCK_SIZE):
            ipad[i] = rkey[i] ^ 0x36
            opad[i] = rkey[i] ^ 0x5C

        self.inner = Sha512()
        self.inner.write(ipad)
        self.outer = Sha512()
        self.outer.write(opad)

        # All three are derived from the key; do not leave them on the stack
        # for the next frame to inherit.
        for i in range(BLOCK_SIZE):
            scrub_u8(rkey[i])
            scrub_u8(ipad[i])
            scrub_u8(opad[i])

    def write(mut self, data: Span[UInt8, _]):
        self.inner.write(data)

    def digest(mut self) -> Digest:
        var t = self.inner.digest()
        self.outer.write(t)
        return self.outer.digest()

    def hexdigest(mut self) -> String:
        return _hex(self.digest())

    def clear(mut self):
        self.inner.clear()
        self.outer.clear()


def hmac_sha512(key: Span[UInt8, _], data: Span[UInt8, _]) -> Digest:
    var h = HmacSha512(key)
    h.write(data)
    return h.digest()


# ----------------------------------------------------------------- pbkdf2


def pbkdf2_hmac_sha512(
    password: Span[UInt8, _], salt: Span[UInt8, _], iterations: Int, dk_len: Int
) raises -> List[UInt8]:
    """PBKDF2 with HMAC-SHA512 as the PRF, per RFC 2898.

    BIP-39 calls this with 2048 iterations and dk_len 64, which is the only
    shape the seed derivation needs, but the general form is cheap to write and
    lets the RFC vectors exercise it.

    The `HmacSha512(password)` state is rebuilt for every block rather than
    cloned, which costs one extra key schedule per 64 output bytes — nothing
    against 2048 iterations.
    """
    if iterations < 1:
        raise Error("pbkdf2 needs at least one iteration")
    if dk_len < 0:
        raise Error("negative output length")

    var out = List[UInt8](capacity=dk_len)
    var blocks = (dk_len + DIGEST_SIZE - 1) // DIGEST_SIZE

    for block in range(1, blocks + 1):
        # U1 = PRF(password, salt || INT_BE32(block))
        var h = HmacSha512(password)
        h.write(salt)
        var counter = Array[UInt8, 4](uninitialized=True)
        for i in range(4):
            counter[i] = UInt8((block >> (24 - 8 * i)) & 0xFF)
        h.write(counter)
        var u = h.digest()

        var acc = u.copy()
        for _ in range(iterations - 1):
            u = hmac_sha512(password, u)
            for i in range(DIGEST_SIZE):
                acc[i] ^= u[i]

        for i in range(DIGEST_SIZE):
            if len(out) < dk_len:
                out.append(acc[i])

        for i in range(DIGEST_SIZE):
            scrub_u8(u[i])
            scrub_u8(acc[i])

    return out^


comptime _HEX = "0123456789abcdef"


def _hex(d: Digest) -> String:
    var out = String()
    for i in range(DIGEST_SIZE):
        var v = Int(d[i])
        out += _HEX[byte=v >> 4]
        out += _HEX[byte=v & 0xF]
    return out^
