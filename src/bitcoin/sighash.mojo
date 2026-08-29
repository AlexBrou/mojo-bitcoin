"""Legacy SIGHASH_ALL, and the midstate trick that makes grinding affordable.

The QSB pinning search varies `(sequence, locktime)` and needs the sighash of
each candidate. Hashing the whole preimage every time would be hopeless: the
QSB script is around 5 KB, which is ~80 SHA-256 blocks per candidate.

But almost all of it is fixed. The preimage is

    version | 01 | prevout | len | scriptCode | sequence | outputs | locktime | type
    +---------------- fixed, ~5 KB -----------+ +---- varies, ~50 bytes ------+

so the SHA-256 state can be advanced over the fixed part once, at setup, and
each candidate only absorbs the tail. That is 2 blocks instead of 80 — the
"midstate trick" the QSB paper describes, and the difference between a search
that is merely expensive and one that is impossible.

`SighashPlan` holds the precomputed state and a tail template with the offsets
of the two varying fields. It allocates nothing and uses the portable SHA-256
backend, so the same code runs in the GPU kernel.

Only what the pinning phase needs is here: one input, SIGHASH_ALL, no
`FindAndDelete`. The digest rounds need `FindAndDelete` over the scriptCode,
which changes the *fixed* part per candidate and so cannot use this at all.

**The scriptCode is hashed exactly as given.** Bitcoin's legacy signature hash
first removes every `OP_CODESEPARATOR` (0xab) from the scriptCode, and the
interpreter removes the signature being checked. Neither is done here, because
for pinning the scriptCode is a fixed blob chosen by the script author. If you
pass a scriptCode containing 0xab, this will disagree with consensus -- and
with bitcoinjs-lib, which does perform the removal. Strip it yourself first.
"""

from std.bit import byte_swap

from sha256 import Backend, Sha256, sha256
from sha256.constants import State as Sha256State

comptime SIGHASH_ALL: UInt32 = 1

# The varying tail is the leftover of the prefix's last partial block (at most
# 63 bytes), plus sequence, the outputs and locktime. A QSB spend with a couple
# of outputs lands around 96 bytes.
#
# Kept small on purpose: this array is thread-private in the GPU kernel, so
# every byte is multiplied by the number of resident threads and spills to
# device memory. `SighashPlan.__init__` raises rather than overrun it.
comptime TAIL_CAP = 192
comptime Sighash = Array[UInt8, 32]


def encode_varint(v: Int, mut out: List[UInt8]) raises:
    if v < 0:
        raise Error("negative varint")
    if v < 0xFD:
        out.append(UInt8(v))
    elif v <= 0xFFFF:
        out.append(0xFD)
        out.append(UInt8(v & 0xFF))
        out.append(UInt8((v >> 8) & 0xFF))
    elif v <= 0xFFFFFFFF:
        out.append(0xFE)
        for i in range(4):
            out.append(UInt8((v >> (8 * i)) & 0xFF))
    else:
        out.append(0xFF)
        for i in range(8):
            out.append(UInt8((v >> (8 * i)) & 0xFF))


def put_u32_le(v: UInt32, mut out: List[UInt8]):
    for i in range(4):
        out.append(UInt8((v >> UInt32(8 * i)) & 0xFF))


def put_u64_le(v: UInt64, mut out: List[UInt8]):
    for i in range(8):
        out.append(UInt8((v >> UInt64(8 * i)) & 0xFF))


struct TxTemplate(Movable):
    """Everything about the spending transaction except the two ground fields.

    One input, because that is what pinning searches over. `txid` is in
    internal byte order — the reverse of how a block explorer displays it.
    """

    var version: UInt32
    var txid: List[UInt8]
    var vout: UInt32
    var script_code: List[UInt8]
    var outputs: List[UInt8]
    """Pre-serialized: the output count as a varint, then each output."""
    var sighash_type: UInt32

    def __init__(
        out self,
        version: UInt32,
        var txid: List[UInt8],
        vout: UInt32,
        var script_code: List[UInt8],
        var outputs: List[UInt8],
        sighash_type: UInt32 = SIGHASH_ALL,
    ) raises:
        if len(txid) != 32:
            raise Error("a txid is 32 bytes")
        self.version = version
        self.txid = txid^
        self.vout = vout
        self.script_code = script_code^
        self.outputs = outputs^
        self.sighash_type = sighash_type

    def prefix(self) raises -> List[UInt8]:
        """The part of the preimage that never changes, up to `sequence`."""
        var out = List[UInt8]()
        put_u32_le(self.version, out)
        encode_varint(1, out)  # one input
        out += self.txid.copy()
        put_u32_le(self.vout, out)
        encode_varint(len(self.script_code), out)
        out += self.script_code.copy()
        return out^

    def suffix(self, locktime: UInt32) raises -> List[UInt8]:
        """Everything after `sequence`."""
        var out = List[UInt8]()
        out += self.outputs.copy()
        put_u32_le(locktime, out)
        put_u32_le(self.sighash_type, out)
        return out^

    def preimage(
        self, sequence: UInt32, locktime: UInt32
    ) raises -> List[UInt8]:
        """The complete sighash preimage. The reference, not the fast path."""
        var out = self.prefix()
        put_u32_le(sequence, out)
        out += self.suffix(locktime)
        return out^


def sighash_reference(
    tmpl: TxTemplate, sequence: UInt32, locktime: UInt32
) raises -> List[UInt8]:
    """SHA256d over the whole preimage, the obvious way.

    Correct and slow. `SighashPlan` must agree with it exactly; that is what
    `tests/test_sighash.mojo` checks.
    """
    var pre = tmpl.preimage(sequence, locktime)
    var first = sha256(pre)
    var second = sha256(first)
    var out = List[UInt8](capacity=32)
    for i in range(32):
        out.append(second[i])
    return out^


struct SighashPlan(Copyable, Movable):
    """The fixed prefix, pre-absorbed. Build once, then call `sighash` freely.
    """

    var state: Sha256State
    """SHA-256 state after `blocks` complete 64-byte blocks."""
    var blocks: Int
    var tail: Array[UInt8, TAIL_CAP]
    var tail_len: Int
    var seq_off: Int
    var lt_off: Int

    def __init__(out self, tmpl: TxTemplate) raises:
        var prefix = tmpl.prefix()
        var suffix = tmpl.suffix(0)

        # Advance over as many whole blocks of the prefix as possible; the
        # remainder has to travel with the tail, since SHA-256 can only be
        # resumed on a block boundary.
        var whole = len(prefix) // 64
        var leftover = len(prefix) - whole * 64

        var h = Sha256[Backend.PORTABLE]()
        h.write(Span(prefix)[0 : whole * 64])
        self.state = h.s
        self.blocks = whole

        self.tail_len = leftover + 4 + len(suffix)
        if self.tail_len > TAIL_CAP:
            raise Error(
                "the varying tail is "
                + String(self.tail_len)
                + " bytes, over the "
                + String(TAIL_CAP)
                + "-byte cap; the outputs are too large for the fast path"
            )

        self.tail = Array[UInt8, TAIL_CAP](fill=0)
        var pos = 0
        for i in range(whole * 64, len(prefix)):
            self.tail[pos] = prefix[i]
            pos += 1
        self.seq_off = pos
        pos += 4  # sequence goes here
        for i in range(len(suffix)):
            self.tail[pos] = suffix[i]
            pos += 1
        # locktime sits four bytes before the sighash type, at the end.
        self.lt_off = self.tail_len - 8

    def __init__(out self, *, copy: Self):
        self.state = copy.state
        self.blocks = copy.blocks
        self.tail = copy.tail.copy()
        self.tail_len = copy.tail_len
        self.seq_off = copy.seq_off
        self.lt_off = copy.lt_off

    def __init__(out self, *, deinit move: Self):
        self.state = move.state
        self.blocks = move.blocks
        self.tail = move.tail^
        self.tail_len = move.tail_len
        self.seq_off = move.seq_off
        self.lt_off = move.lt_off


@always_inline
def sighash_from_plan(
    state: Sha256State,
    blocks: Int,
    tail: Array[UInt8, TAIL_CAP],
    tail_len: Int,
    seq_off: Int,
    lt_off: Int,
    sequence: UInt32,
    locktime: UInt32,
) -> Sighash:
    """SHA256d of the preimage, resuming from the precomputed state.

    Takes the plan's fields loose rather than as a struct so a GPU kernel can
    pass them straight out of its parameter buffer.
    """
    var buf = tail.copy()
    for i in range(4):
        buf[seq_off + i] = UInt8((sequence >> UInt32(8 * i)) & 0xFF)
        buf[lt_off + i] = UInt8((locktime >> UInt32(8 * i)) & 0xFF)

    var h = Sha256[Backend.PORTABLE]()
    h.s = state
    h.buf_len = 0
    h.total = UInt64(blocks * 64)
    h.write(Span(buf)[0:tail_len])
    var first = h.digest()

    var g = Sha256[Backend.PORTABLE]()
    g.write(first)
    return g.digest()


@always_inline
def sighash_of(
    plan: SighashPlan, sequence: UInt32, locktime: UInt32
) -> Sighash:
    return sighash_from_plan(
        plan.state,
        plan.blocks,
        plan.tail,
        plan.tail_len,
        plan.seq_off,
        plan.lt_off,
        sequence,
        locktime,
    )
