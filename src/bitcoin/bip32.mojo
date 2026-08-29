"""BIP-32 hierarchical deterministic keys.

```mojo
var ctx = Secp256k1()
var master = ExtendedPrivkey.from_seed(seed)
var key = derive_path(ctx, master, "m/84'/0'/0'/0/0")
```

Private derivation only. There is no `CKDpub` and no watch-only mode here — the
brief was to derive key pairs from a path, and a public-parent derivation path
buys nothing when the seed is already in hand. `serialize` can still emit an
xpub, because that costs three lines and makes the BIP-32 test vectors usable
as the oracle.

The one arithmetic subtlety: a child key is `IL + parent mod n`, and BIP-32
requires that `IL >= n` or a zero result be rejected and the index skipped.
That branch has a probability around 2^-127 and has never been observed, which
is exactly why it is easy to leave out and impossible to test against a vector.
`derive_child` implements it and says so.
"""

from sha256 import sha256

from secp256k1.api import Secp256k1
from secp256k1.group import Ge
from secp256k1.scalar import Scalar

from .encoding import base58check_encode
from .ripemd160 import ripemd160
from .scrub import scrub_u8
from .sha512 import hmac_sha512

comptime HARDENED: UInt32 = 0x80000000
comptime MASTER_KEY_SALT = "Bitcoin seed"


struct ExtendedPrivkey(Copyable, ImplicitlyCopyable, Movable):
    """A private key plus the chain code that lets it have children.

    The copy and move constructors are written out by hand: `Array` is not
    `ImplicitlyCopyable`, so a struct holding one cannot synthesize them.
    """

    var key: Array[UInt8, 32]
    var chain_code: Array[UInt8, 32]
    var depth: UInt8
    var parent_fingerprint: UInt32
    var child_number: UInt32

    def __init__(
        out self,
        var key: Array[UInt8, 32],
        var chain_code: Array[UInt8, 32],
        depth: UInt8,
        parent_fingerprint: UInt32,
        child_number: UInt32,
    ):
        self.key = key^
        self.chain_code = chain_code^
        self.depth = depth
        self.parent_fingerprint = parent_fingerprint
        self.child_number = child_number

    def __init__(out self, *, copy: Self):
        self.key = copy.key.copy()
        self.chain_code = copy.chain_code.copy()
        self.depth = copy.depth
        self.parent_fingerprint = copy.parent_fingerprint
        self.child_number = copy.child_number

    def __init__(out self, *, deinit move: Self):
        self.key = move.key^
        self.chain_code = move.chain_code^
        self.depth = move.depth
        self.parent_fingerprint = move.parent_fingerprint
        self.child_number = move.child_number

    @staticmethod
    def from_seed(seed: Span[UInt8, _]) raises -> ExtendedPrivkey:
        """The master key, from a BIP-39 seed.

        BIP-32 wants 128 to 512 bits of seed. BIP-39 always hands over 512.
        """
        if len(seed) < 16 or len(seed) > 64:
            raise Error("a BIP-32 seed is between 16 and 64 bytes")
        var i = hmac_sha512(MASTER_KEY_SALT.as_bytes(), seed)
        var key = Array[UInt8, 32](uninitialized=True)
        var cc = Array[UInt8, 32](uninitialized=True)
        for j in range(32):
            key[j] = i[j]
            cc[j] = i[32 + j]
        for j in range(64):
            scrub_u8(i[j])

        # IL must be a valid secret key. As above, unreachable in practice.
        var s = Scalar.from_bytes(key)
        if s[1] or s[0].is_zero():
            raise Error("seed produced an invalid master key; use another seed")
        return ExtendedPrivkey(key^, cc^, 0, 0, 0)

    def secret_bytes(self) -> List[UInt8]:
        var out = List[UInt8](capacity=32)
        for i in range(32):
            out.append(self.key[i])
        return out^

    def pubkey(self, ctx: Secp256k1) raises -> Ge:
        var r = ctx.pubkey_create(self.secret_bytes())
        if not r[1]:
            raise Error("extended key does not hold a valid secret key")
        return r[0]

    def fingerprint(self, ctx: Secp256k1) raises -> UInt32:
        """The first four bytes of HASH160 of this key's public key.

        Only an identifier — collisions are possible and BIP-32 does not care.
        """
        var h = ripemd160(sha256(self.pubkey(ctx).serialize33()))
        return (
            (UInt32(h[0]) << 24)
            | (UInt32(h[1]) << 16)
            | (UInt32(h[2]) << 8)
            | UInt32(h[3])
        )

    def clear(mut self):
        """Wipe the key and the chain code.

        The chain code matters too: with a chain code and one child private
        key, every sibling in a non-hardened branch can be recovered.
        """
        for i in range(32):
            scrub_u8(self.key[i])
            scrub_u8(self.chain_code[i])

    def serialize(
        self, ctx: Secp256k1, version: UInt32, private: Bool
    ) raises -> String:
        """The 78-byte extended key, Base58Check encoded.

        `version` picks the prefix — xprv/xpub, or the SLIP-132 zprv/zpub and
        yprv/ypub in `Network`. Present so the published BIP-32 and BIP-84 test
        vectors can be compared directly; nothing in this library consumes it.
        """
        var out = List[UInt8](capacity=78)
        for i in range(4):
            out.append(UInt8((version >> UInt32(24 - 8 * i)) & 0xFF))
        out.append(self.depth)
        for i in range(4):
            out.append(
                UInt8((self.parent_fingerprint >> UInt32(24 - 8 * i)) & 0xFF)
            )
        for i in range(4):
            out.append(UInt8((self.child_number >> UInt32(24 - 8 * i)) & 0xFF))
        for i in range(32):
            out.append(self.chain_code[i])
        if private:
            out.append(0)
            for i in range(32):
                out.append(self.key[i])
        else:
            out += self.pubkey(ctx).serialize33()
        return base58check_encode(out)


def derive_child(
    ctx: Secp256k1, parent: ExtendedPrivkey, index: UInt32
) raises -> ExtendedPrivkey:
    """CKDpriv: one step down the tree.

    Hardened (`index >= 2^31`) feeds the *private* key into the HMAC, which is
    what stops a leaked chain code plus one child key from unwinding the
    parent. Non-hardened feeds the public key, which is what makes an xpub able
    to derive addresses — and what makes the GPU vanity search possible, since
    every sibling's tweak can be computed independently.
    """
    var data = List[UInt8](capacity=37)
    if index >= HARDENED:
        data.append(0)
        for i in range(32):
            data.append(parent.key[i])
    else:
        data += parent.pubkey(ctx).serialize33()
    for i in range(4):
        data.append(UInt8((index >> UInt32(24 - 8 * i)) & 0xFF))

    var cc_span = List[UInt8](capacity=32)
    for i in range(32):
        cc_span.append(parent.chain_code[i])
    var i_hash = hmac_sha512(cc_span, data)

    var il = List[UInt8](capacity=32)
    for j in range(32):
        il.append(i_hash[j])

    # BIP-32: if IL >= n, or the sum is zero, this index is invalid and the
    # caller should move to index+1. Probability ~2^-127 — no test vector
    # reaches it, so it is written from the specification and left in.
    var t = Scalar.from_bytes(il)
    if t[1]:
        raise Error(
            "child index "
            + String(index)
            + " produced IL >= n; retry with the next index"
        )
    var kpar = Scalar.from_bytes(parent.key)
    var child = t[0] + kpar[0]
    if child.is_zero():
        raise Error(
            "child index "
            + String(index)
            + " produced a zero key; retry with the next index"
        )

    var kb = child.to_bytes()
    var key = Array[UInt8, 32](uninitialized=True)
    var cc = Array[UInt8, 32](uninitialized=True)
    for j in range(32):
        key[j] = kb[j]
        cc[j] = i_hash[32 + j]

    var fp = parent.fingerprint(ctx)
    for j in range(64):
        scrub_u8(i_hash[j])
    return ExtendedPrivkey(key^, cc^, parent.depth + 1, fp, index)


def parse_path(path: StringSlice) raises -> List[UInt32]:
    """ "m/84'/0'/0'/0/0" -> [84|H, 0|H, 0|H, 0, 0].

    Accepts `'`, `h` or `H` for hardened, a leading `m/` or `M/` or neither,
    and rejects anything else rather than guessing.
    """
    var s = String(String(path).strip())
    var out = List[UInt32]()
    # "m" alone is the master key: a path with no steps.
    if s == "m" or s == "M":
        return out^
    var body = String(s)
    if body.startswith("m/") or body.startswith("M/"):
        var tail = String(body[byte = 2 : body.byte_length()])
        body = tail^
    # Anything else empty -- "", "m/", a bare "/" -- is malformed rather than a
    # request for the master key, and saying so beats deriving the wrong key.
    if body.byte_length() == 0:
        raise Error("'" + String(path) + "' is not a derivation path")

    for part in body.split("/"):
        var seg = String(String(part).strip())
        if seg.byte_length() == 0:
            raise Error(
                "empty component in derivation path '" + String(path) + "'"
            )
        var hardened = False
        var last = seg.as_bytes()[seg.byte_length() - 1]
        if last == 0x27 or last == 0x68 or last == 0x48:  # ' h H
            hardened = True
            var head = String(seg[byte = 0 : seg.byte_length() - 1])
            seg = head^
        if seg.byte_length() == 0:
            raise Error("derivation path component has no index")

        var value: UInt64 = 0
        var digits = seg.as_bytes()
        for i in range(len(digits)):
            var c = digits[i]
            if c < 0x30 or c > 0x39:
                raise Error(
                    "'"
                    + seg
                    + "' is not a number in derivation path '"
                    + String(path)
                    + "'"
                )
            value = value * 10 + UInt64(c - 0x30)
            if value > 0xFFFFFFFF:
                raise Error("derivation path index is too large")
        if hardened:
            if value >= UInt64(HARDENED):
                raise Error(
                    "hardened index must be below 2^31 before the ' is applied"
                )
            value += UInt64(HARDENED)
        out.append(UInt32(value))
    return out^


def derive_path(
    ctx: Secp256k1, master: ExtendedPrivkey, path: StringSlice
) raises -> ExtendedPrivkey:
    """Walk a whole path from a master key.

    Intermediate keys are wiped as the walk moves past them.
    """
    var indices = parse_path(path)
    var cur = master.copy()
    for i in range(len(indices)):
        var next = derive_child(ctx, cur, indices[i])
        if i != 0:
            cur.clear()
        cur = next^
    return cur^
