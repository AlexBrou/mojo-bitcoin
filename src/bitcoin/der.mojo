"""The hash-to-signature puzzle predicate.

QSB's proof of work is this: take the RIPEMD-160 of a transaction-bound public
key, and ask whether the resulting 20 bytes happen to parse as a DER-encoded
ECDSA signature. A random 20-byte string does with probability 2^-46.4, and
that is the whole difficulty of the scheme.

The layout a candidate has to match, for `OP_CHECKSIGVERIFY` to accept it:

    30 <len> 02 <rlen> <r ...> 02 <slen> <s ...> <sighash byte>
    |                                                        |
    +------------------ 19 bytes of DER ---------------------+ 1

which pins `len` to 17 and forces `rlen + slen == 13`. There are exactly twelve
shapes, `(rlen, slen)` from `(1, 12)` to `(12, 1)`, and that is what makes this
testable: valid instances can be *constructed* rather than searched for. See
`tests/test_der.mojo`.

Consensus, not policy. `SCRIPT_VERIFY_STRICTENC` and the low-S rule are policy
flags, so neither the sighash byte nor the high half of `s` is constrained
here — matching the 2^-46.4 figure. A stricter predicate would reject
candidates that a miner would actually accept.

No heap and no branches on anything the compiler cannot see, so the same code
runs in the GPU kernel.
"""

comptime PUZZLE_LEN = 20
comptime Candidate = Array[UInt8, PUZZLE_LEN]

# The DER body is everything after the 0x30 tag and its length byte, and the
# trailing sighash byte is not part of it.
comptime DER_BODY_LEN = PUZZLE_LEN - 3  # 17
comptime INT_TOTAL = PUZZLE_LEN - 7  # rlen + slen == 13


struct PuzzleMode:
    """Which predicate a search is running.

    `DER` is the real thing at 2^-46.4. `LEADING_ZEROS` is the test harness:
    the same pipeline, the same kernel, a predicate whose difficulty is a
    parameter. Without it there would be no way to exercise the search end to
    end — a 2^46 event does not happen in a test suite.
    """

    comptime DER = 0
    comptime LEADING_ZEROS = 1
    comptime DER_PARTIAL = 2


@always_inline
def _der_int_ok(b: Candidate, off: Int, length: Int) -> Bool:
    """A DER INTEGER must be positive and minimally encoded."""
    if length == 0:
        return False
    var first = b[off]
    # Negative: DER integers are signed, and a signature's r and s are not.
    if (first & 0x80) != 0:
        return False
    # A leading zero byte is only allowed when the next byte would otherwise
    # read as negative; anything else is non-minimal.
    if length > 1 and first == 0 and (b[off + 1] & 0x80) == 0:
        return False
    return True


def is_valid_der(b: Candidate) -> Bool:
    """Whether these 20 bytes are a signature Bitcoin's consensus rules accept.
    """
    if b[0] != 0x30:
        return False
    if Int(b[1]) != DER_BODY_LEN:
        return False
    if b[2] != 0x02:
        return False

    var rlen = Int(b[3])
    # rlen must leave room for the 0x02 tag, the s length byte, at least one
    # byte of s, and the sighash byte.
    if rlen < 1 or rlen > INT_TOTAL - 1:
        return False
    if b[4 + rlen] != 0x02:
        return False

    var slen = Int(b[5 + rlen])
    if slen != INT_TOTAL - rlen:
        return False

    if not _der_int_ok(b, 4, rlen):
        return False
    if not _der_int_ok(b, 6 + rlen, slen):
        return False
    # b[19] is the sighash type. Consensus does not constrain it.
    return True


@always_inline
def _leading_zero_bits_ok(b: Candidate, bits: Int) -> Bool:
    var full = bits >> 3
    for i in range(full):
        if b[i] != 0:
            return False
    var rest = bits & 7
    if rest != 0:
        if (b[full] >> UInt8(8 - rest)) != 0:
            return False
    return True


def der_partial(b: Candidate, level: Int) -> Bool:
    """The first `level` structural constraints of the DER test.

    The full predicate is a chain of near-independent checks, so its difficulty
    decomposes -- and that is what makes a real solve demonstrable on one
    machine. Each level is a genuine prefix of the mainnet puzzle, not a
    different puzzle:

    | level | adds                        | probability |
    |------:|-----------------------------|------------:|
    |     1 | `b[0] == 0x30`              |      2^-8   |
    |     2 | `b[1] == 17`                |      2^-16  |
    |     3 | `b[2] == 0x02`              |      2^-24  |
    |     4 | `rlen` in 1..12             |      2^-28.4|
    |     5 | `b[4+rlen] == 0x02`         |      2^-36.4|
    |     6 | `b[5+rlen] == 13 - rlen`    |      2^-44.4|
    |     7 | r and s positive, minimal   |      2^-46.4|

    Level 7 is `is_valid_der`. A solve at level 4 satisfies exactly the same
    bytes a mainnet solve does, for 2^18 times less work.
    """
    if level <= 0:
        return True
    if b[0] != 0x30:
        return False
    if level == 1:
        return True
    if Int(b[1]) != DER_BODY_LEN:
        return False
    if level == 2:
        return True
    if b[2] != 0x02:
        return False
    if level == 3:
        return True

    var rlen = Int(b[3])
    if rlen < 1 or rlen > INT_TOTAL - 1:
        return False
    if level == 4:
        return True
    if b[4 + rlen] != 0x02:
        return False
    if level == 5:
        return True
    if Int(b[5 + rlen]) != INT_TOTAL - rlen:
        return False
    if level == 6:
        return True
    return _der_int_ok(b, 4, rlen) and _der_int_ok(
        b, 6 + rlen, INT_TOTAL - rlen
    )


@always_inline
def matches(b: Candidate, mode: Int, bits: Int) -> Bool:
    """The predicate the search is looking for.

    Dispatching here rather than at the call site keeps the CPU and GPU paths
    running literally the same test, which is what makes their agreement mean
    something.
    """
    if mode == PuzzleMode.LEADING_ZEROS:
        return _leading_zero_bits_ok(b, bits)
    if mode == PuzzleMode.DER_PARTIAL:
        return der_partial(b, bits)
    return is_valid_der(b)


def der_shape(b: Candidate) -> Tuple[Int, Int]:
    """`(rlen, slen)` for a valid candidate, or `(-1, -1)`. For reporting."""
    if not is_valid_der(b):
        return (-1, -1)
    var rlen = Int(b[3])
    return (rlen, INT_TOTAL - rlen)
