"""Searching a seed's own address space for a substring.

Every address this finds is a real BIP-32 child of the seed you already have.
Nothing here generates new keys or hunts for a key that happens to hash well —
it walks `m/84'/0'/0'/0/i` for increasing `i` and reports the `i` whose address
contains what you asked for. The result is spendable by the same seed phrase,
and by any wallet that can be told to scan far enough down the chain.

The work per candidate:

    IL   = HMAC-SHA512(chain code, parent pubkey || i)      one HMAC
    k    = IL + parent key           (mod n)                cheap
    P    = k * G                                            ~95% of the time
    addr = encode(RIPEMD160(SHA256(P)))                     cheap
    match?

`k * G` dominates, which is the whole reason this is worth putting on a GPU.
The derivation is deliberately expressed as an independent function of `i`, with
no chaining between candidates, so the GPU path can compute any subrange in any
order and get identical answers.

Note the shape of what that costs: because the tweak is derived from the
*public* key (non-hardened derivation), the same independence that makes this
parallel would also let anyone holding the account xpub compute every address
in the branch. That is normal BIP-32 and not a weakness introduced here, but it
is why the search runs on a chain-level key and never needs the master key
after setup.
"""

from sha256 import Backend

from secp256k1.api import Secp256k1
from secp256k1.ecmult import EcmultGenContext
from secp256k1.scalar import Scalar

from .addrfast import (
    AddrBuf,
    AddrKind,
    ADDR_CAP,
    B58_ALPHABET,
    BECH32_CHARSET,
    HRP_LEN,
    Hash160,
    contains,
    hash160_into,
    p2pkh_into,
    p2sh_p2wpkh_into,
    p2wpkh_into,
    serialize33_into,
    starts_at,
)
from .address import Network, wif_encode
from .bip32 import ExtendedPrivkey, derive_path
from .scrub import scrub_u8
from .sha512 import hmac_sha512

comptime MAX_NEEDLE = 32


# ------------------------------------------------------------------ target


struct VanityTarget(Copyable, ImplicitlyCopyable, Movable):
    """What to look for, checked for possibility before any work starts.

    A target that cannot occur is rejected at construction rather than searched
    for forever. `bc1q...` addresses are base32 over a charset that omits
    `1`, `b`, `i` and `o`; base58 omits `0`, `O`, `I` and `l`. Asking for
    "bob" in a bech32 address is not a hard search, it is an impossible one,
    and a tool that spins silently on that is broken.
    """

    var needle: Array[UInt8, MAX_NEEDLE]
    var needle_len: Int
    var kind: Int
    var prefix_only: Bool
    var fold_case: Bool
    var skip: Int
    """How many leading characters every address of this kind shares."""

    def __init__(
        out self,
        text: StringSlice,
        kind: Int,
        net: Network,
        prefix_only: Bool = False,
        fold_case: Bool = False,
    ) raises:
        var b = text.as_bytes()
        if len(b) == 0:
            raise Error("the target cannot be empty")
        if len(b) > MAX_NEEDLE:
            raise Error(
                "target is longer than "
                + String(MAX_NEEDLE)
                + " characters, which no address could contain"
            )

        self.needle = Array[UInt8, MAX_NEEDLE](fill=0)
        self.needle_len = len(b)
        self.kind = kind
        self.prefix_only = prefix_only
        self.fold_case = fold_case

        if kind == AddrKind.P2WPKH:
            # bech32 addresses are lowercase, so a case-sensitive search for an
            # uppercase character can never hit.
            self.fold_case = True
            self.skip = len(net.hrp.as_bytes()) + 2  # "bc" + "1" + "q"
            for i in range(len(b)):
                var c = _lower_byte(b[i])
                if _index_in(BECH32_CHARSET.as_bytes(), c) < 0:
                    raise Error(
                        "'"
                        + String(text)
                        + "' can never appear in a bech32 address: the"
                        " character '"
                        + _char(c)
                        + "' is not in the bech32 charset, which omits 1, b, i"
                        " and o"
                    )
                self.needle[i] = c
        else:
            self.skip = 1  # the "1" or "3" every such address starts with
            for i in range(len(b)):
                var c = b[i]
                if _index_in(B58_ALPHABET.as_bytes(), c) < 0:
                    var folded = _swap_case(c)
                    if (
                        not fold_case
                        or _index_in(B58_ALPHABET.as_bytes(), folded) < 0
                    ):
                        raise Error(
                            "'"
                            + String(text)
                            + "' can never appear in a base58 address: the"
                            " character '"
                            + _char(c)
                            + "' is not in the base58 alphabet, which omits 0,"
                            " O, I and l"
                        )
                self.needle[i] = c

    def __init__(out self, *, copy: Self):
        self.needle = copy.needle.copy()
        self.needle_len = copy.needle_len
        self.kind = copy.kind
        self.prefix_only = copy.prefix_only
        self.fold_case = copy.fold_case
        self.skip = copy.skip

    def __init__(out self, *, deinit move: Self):
        self.needle = move.needle^
        self.needle_len = move.needle_len
        self.kind = move.kind
        self.prefix_only = move.prefix_only
        self.fold_case = move.fold_case
        self.skip = move.skip

    def text(self) -> String:
        var b = List[UInt8](capacity=self.needle_len)
        for i in range(self.needle_len):
            b.append(self.needle[i])
        return String(StringSlice(unsafe_from_utf8=b))

    def expected_attempts(self) -> Float64:
        """Roughly how many addresses to expect to look at.

        Exact for prefix mode. For substring mode it treats the candidate
        positions as independent, which they are not — overlapping placements
        are correlated — so it is a slight underestimate for needles with
        repeated characters. Close enough to tell "a second" from "a week".
        """
        var alphabet = (
            BECH32_CHARSET.as_bytes() if self.kind
            == AddrKind.P2WPKH else B58_ALPHABET.as_bytes()
        )
        # Probability that one position matches: count how many alphabet
        # characters satisfy each needle character under the case rule.
        var p = 1.0
        for i in range(self.needle_len):
            var hits = 0
            for j in range(len(alphabet)):
                var a = alphabet[j]
                var b = self.needle[i]
                if self.fold_case:
                    a = _lower_byte(a)
                    b = _lower_byte(b)
                if a == b:
                    hits += 1
            if hits == 0:
                return Float64(1e308)
            p *= Float64(hits) / Float64(len(alphabet))

        if self.prefix_only:
            return 1.0 / p

        var length = 42 if self.kind == AddrKind.P2WPKH else 34
        var positions = length - self.skip - self.needle_len + 1
        if positions < 1:
            return Float64(1e308)
        var miss = (1.0 - p) ** Float64(positions)
        if miss >= 1.0:
            return Float64(1e308)
        return 1.0 / (1.0 - miss)


@always_inline
def _lower_byte(c: UInt8) -> UInt8:
    return c + 32 if c >= 0x41 and c <= 0x5A else c


@always_inline
def _swap_case(c: UInt8) -> UInt8:
    if c >= 0x41 and c <= 0x5A:
        return c + 32
    if c >= 0x61 and c <= 0x7A:
        return c - 32
    return c


def _index_in(alphabet: Span[UInt8, _], c: UInt8) -> Int:
    for i in range(len(alphabet)):
        if alphabet[i] == c:
            return i
    return -1


def _char(c: UInt8) -> String:
    return chr(Int(c))


# ------------------------------------------------------- the parent to walk


struct ChainKey(Movable):
    """A BIP-32 parent prepared for deriving many children cheaply.

    Holds only what `derive_child` actually reads on the hot path — the chain
    code, the parent secret as a `Scalar` (parsed once, not per candidate) and
    the parent's compressed public key (recomputed per candidate would be an
    extra `k*G` on top of the one that matters).
    """

    var chain_code: Array[UInt8, 32]
    var secret: Scalar
    var pub33: Array[UInt8, 33]
    var path: String
    var depth: UInt8

    def __init__(
        out self, ctx: Secp256k1, key: ExtendedPrivkey, path: String
    ) raises:
        self.chain_code = key.chain_code.copy()
        var s = Scalar.from_bytes(key.key)
        if s[1] or s[0].is_zero():
            raise Error("chain key does not hold a valid secret")
        self.secret = s[0]
        self.pub33 = serialize33_into(key.pubkey(ctx))
        self.path = path
        self.depth = key.depth

    @staticmethod
    def at_path(
        ctx: Secp256k1, master: ExtendedPrivkey, path: String
    ) raises -> ChainKey:
        var k = derive_path(ctx, master, path)
        var out = ChainKey(ctx, k, path)
        k.clear()
        return out^

    def child_secret(self, index: UInt32) -> Tuple[Scalar, Bool]:
        """CKDpriv for one non-hardened index, as a pure function of `index`.

        Returns `(key, False)` for the ~2^-127 indices BIP-32 declares invalid,
        which the caller skips.
        """
        var data = Array[UInt8, 37](uninitialized=True)
        for i in range(33):
            data[i] = self.pub33[i]
        for i in range(4):
            data[33 + i] = UInt8((index >> UInt32(24 - 8 * i)) & 0xFF)

        var i_hash = hmac_sha512(self.chain_code, data)
        var il = Array[UInt8, 32](uninitialized=True)
        for j in range(32):
            il[j] = i_hash[j]
        for j in range(64):
            scrub_u8(i_hash[j])

        var t = Scalar.from_bytes(il)
        if t[1]:
            return (Scalar.zero(), False)
        var child = t[0] + self.secret
        if child.is_zero():
            return (Scalar.zero(), False)
        return (child, True)

    def clear(mut self):
        for i in range(32):
            scrub_u8(self.chain_code[i])
        self.secret.clear()


# ------------------------------------------------------------------ search


@fieldwise_init
struct VanityHit(Copyable, Movable):
    var index: UInt32
    var address: String
    var wif: String
    var path: String


@always_inline
def encode_address(
    h: Hash160, kind: Int, net: Network, mut out: AddrBuf
) -> Int:
    """Dispatch to the right allocation-free encoder."""
    if kind == AddrKind.P2WPKH:
        var hrp = Array[UInt8, HRP_LEN](uninitialized=True)
        var hb = net.hrp.as_bytes()
        for i in range(HRP_LEN):
            hrp[i] = hb[i]
        return p2wpkh_into(h, hrp, out)
    if kind == AddrKind.P2SH_P2WPKH:
        return p2sh_p2wpkh_into(h, net.p2sh, out)
    return p2pkh_into(h, net.p2pkh, out)


def address_of(
    gen: EcmultGenContext,
    ck: ChainKey,
    index: UInt32,
    kind: Int,
    net: Network,
) raises -> String:
    """One address, for reporting a hit or checking a test vector."""
    var ks = ck.child_secret(index)
    if not ks[1]:
        raise Error("index " + String(index) + " is not a valid child")
    var p = gen.mult(ks[0]).to_ge_var()
    var h = hash160_into(serialize33_into(p))
    var buf = AddrBuf(fill=0)
    var n = encode_address(h, kind, net, buf)
    return _buf_to_string(buf, n)


def _buf_to_string(buf: AddrBuf, n: Int) -> String:
    """Addresses are ASCII, so the bytes are already valid UTF-8."""
    var b = List[UInt8](capacity=n)
    for i in range(n):
        b.append(buf[i])
    return String(StringSlice(unsafe_from_utf8=b))


def search_cpu(
    ctx: Secp256k1,
    ck: ChainKey,
    target: VanityTarget,
    net: Network,
    start: UInt32 = 0,
    count: Int = 1000000,
    want: Int = 1,
) raises -> List[VanityHit]:
    """Walk `count` consecutive indices on one core and collect matches.

    Stops early once `want` hits are in hand. The loop body allocates nothing
    until something actually matches — see `addrfast.mojo` for why that matters
    to the benchmark being honest.
    """
    var hits = List[VanityHit]()
    var buf = AddrBuf(fill=0)

    for offset in range(count):
        var index = start + UInt32(offset)
        # Non-hardened indices only; 2^31 and above would need the private
        # parent and would not be derivable from an xpub.
        if index >= 0x80000000:
            break

        var ks = ck.child_secret(index)
        if not ks[1]:
            continue
        var p = ctx.gen.mult(ks[0]).to_ge_var()
        var h = hash160_into(serialize33_into(p))
        var n = encode_address(h, target.kind, net, buf)

        var matched: Bool
        if target.prefix_only:
            matched = starts_at(
                buf,
                n,
                target.needle,
                target.needle_len,
                target.skip,
                target.fold_case,
            )
        else:
            matched = contains(
                buf,
                n,
                target.needle,
                target.needle_len,
                target.skip,
                target.fold_case,
            )
        if not matched:
            continue

        var sk = ks[0].to_bytes()
        hits.append(
            VanityHit(
                index,
                _buf_to_string(buf, n),
                wif_encode(sk, net),
                ck.path + "/" + String(index),
            )
        )
        if len(hits) >= want:
            break
    return hits^


def count_matches_cpu(
    ctx: Secp256k1,
    ck: ChainKey,
    target: VanityTarget,
    net: Network,
    start: UInt32,
    count: Int,
) raises -> Int:
    """Walk a range and return how many addresses matched.

    The CPU side of the benchmark. It is deliberately the same shape as
    `count_matches_gpu`: identical work per candidate, and a return value
    derived from every result, so neither the optimizer can delete the loop nor
    can the two sides be accused of measuring different things.

    Returning the count also makes the benchmark self-checking — the two
    implementations must agree on it, or the comparison is meaningless.
    """
    var found = 0
    var buf = AddrBuf(fill=0)
    for offset in range(count):
        var index = start + UInt32(offset)
        var ks = ck.child_secret(index)
        if not ks[1]:
            continue
        var p = ctx.gen.mult(ks[0]).to_ge_var()
        var h = hash160_into(serialize33_into(p))
        var n = encode_address(h, target.kind, net, buf)
        var hit: Bool
        if target.prefix_only:
            hit = starts_at(
                buf,
                n,
                target.needle,
                target.needle_len,
                target.skip,
                target.fold_case,
            )
        else:
            hit = contains(
                buf,
                n,
                target.needle,
                target.needle_len,
                target.skip,
                target.fold_case,
            )
        if hit:
            found += 1
    return found
