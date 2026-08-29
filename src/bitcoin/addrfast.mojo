"""Address encoding with no heap, for the search loops.

`address.mojo` is the readable version and returns a `String`. It is the wrong
shape for a vanity search: one heap allocation per candidate, at millions of
candidates, is most of the runtime. Benchmarking a GPU against a CPU baseline
that spends its time in `malloc` would be measuring the wrong thing — the kind
of mistake the secp256k1 repo's notes already warn about.

So everything here works in fixed-size `Array`s and returns a filled buffer
plus a length. Nothing allocates, nothing raises, and no operation needs
64-bit-only or intrinsic instructions, which is also what will let the same
code compile into a GPU kernel later.

`tests/test_addrfast.mojo` checks every function against `address.mojo` over
random hashes, so the fast path can never silently diverge from the readable
one.
"""

from sha256 import Backend, Sha256

from secp256k1.group import Ge

from .ripemd160 import Ripemd160

comptime H160_LEN = 20
# The longest address here is a 34-character Base58Check P2PKH. 64 leaves room
# and keeps the buffer a convenient size.
comptime ADDR_CAP = 64

comptime B58_ALPHABET = (
    "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
)
comptime BECH32_CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"

comptime Hash160 = Array[UInt8, H160_LEN]
comptime AddrBuf = Array[UInt8, ADDR_CAP]
comptime Pubkey33 = Array[UInt8, 33]

# Both human-readable parts this library uses are two characters, which is what
# lets the checksum input be a fixed-size array.
comptime HRP_LEN = 2


struct AddrKind:
    """Which encoding a search is looking at."""

    comptime P2WPKH = 0
    comptime P2PKH = 1
    comptime P2SH_P2WPKH = 2


@always_inline
def serialize33_into(p: Ge) -> Pubkey33:
    """The compressed public key, straight out of the field limbs.

    `Ge.serialize33` returns a `List`; this is the same 33 bytes written into an
    `Array`. The limb shuffling is `Fe.to_bytes` inlined — five 52-bit limbs
    repacked into four big-endian 64-bit words.
    """
    var x = p.x
    var y = p.y
    x.normalize()
    y.normalize()

    var out = Pubkey33(uninitialized=True)
    out[0] = 0x03 if y.is_odd_norm() else 0x02
    var w0 = (x.n4 << 16) | (x.n3 >> 36)
    var w1 = (x.n3 << 28) | (x.n2 >> 24)
    var w2 = (x.n2 << 40) | (x.n1 >> 12)
    var w3 = (x.n1 << 52) | x.n0
    comptime for i in range(8):
        out[1 + i] = UInt8((w0 >> UInt64(56 - 8 * i)) & 0xFF)
        out[9 + i] = UInt8((w1 >> UInt64(56 - 8 * i)) & 0xFF)
        out[17 + i] = UInt8((w2 >> UInt64(56 - 8 * i)) & 0xFF)
        out[25 + i] = UInt8((w3 >> UInt64(56 - 8 * i)) & 0xFF)
    return out^


@always_inline
def hash160_into[backend: Int = Backend.AUTO](data: Span[UInt8, _]) -> Hash160:
    """RIPEMD160(SHA256(data)) into a fixed array.

    `backend` picks the SHA-256 implementation. The default resolves to the
    ARMv8 crypto extension on Apple silicon; a GPU kernel must pass
    `Backend.PORTABLE`, since the intrinsic does not exist there.
    """
    var s = Sha256[backend]()
    s.write(data)
    var r = Ripemd160()
    r.write(s.digest())
    return r.digest()


@always_inline
def _sha256d_prefix4[
    backend: Int = Backend.AUTO
](data: Span[UInt8, _]) -> Array[UInt8, 4]:
    """The four Base58Check checksum bytes."""
    var a = Sha256[backend]()
    a.write(data)
    var b = Sha256[backend]()
    b.write(a.digest())
    var d = b.digest()
    var out = Array[UInt8, 4](uninitialized=True)
    for i in range(4):
        out[i] = d[i]
    return out^


# --------------------------------------------------------------- bech32 v0


@always_inline
def _bech32_polymod_step(chk: UInt32, value: UInt32) -> UInt32:
    """One step of the BIP-173 BCH checksum."""
    var top = chk >> 25
    var out = ((chk & 0x1FFFFFF) << 5) ^ value
    if (top >> 0) & 1 != 0:
        out ^= 0x3B6A57B2
    if (top >> 1) & 1 != 0:
        out ^= 0x26508E6D
    if (top >> 2) & 1 != 0:
        out ^= 0x1EA119FA
    if (top >> 3) & 1 != 0:
        out ^= 0x3D4233DD
    if (top >> 4) & 1 != 0:
        out ^= 0x2A1462B3
    return out


def p2wpkh_into(
    h: Hash160, hrp: Array[UInt8, HRP_LEN], mut out: AddrBuf
) -> Int:
    """Write a native segwit v0 address and return its length.

    Layout for the mainnet `bc` prefix: `bc` `1` then 33 data characters
    (witness version 0, plus the 20-byte program regrouped into 32 five-bit
    values) then 6 checksum characters — 42 in total.
    """
    # Witness version, then the program regrouped 8 bits -> 5 bits. 20 bytes is
    # 160 bits, exactly 32 groups, so this never pads.
    var data = Array[UInt8, 33](uninitialized=True)
    data[0] = 0
    var acc: UInt32 = 0
    var bits: Int = 0
    var n = 1
    for i in range(H160_LEN):
        acc = (acc << 8) | UInt32(h[i])
        bits += 8
        while bits >= 5:
            bits -= 5
            data[n] = UInt8((acc >> UInt32(bits)) & 31)
            n += 1

    # Checksum over expand(hrp) || data || six zeros.
    var chk: UInt32 = 1
    for i in range(HRP_LEN):
        chk = _bech32_polymod_step(chk, UInt32(hrp[i]) >> 5)
    chk = _bech32_polymod_step(chk, 0)
    for i in range(HRP_LEN):
        chk = _bech32_polymod_step(chk, UInt32(hrp[i]) & 31)
    for i in range(33):
        chk = _bech32_polymod_step(chk, UInt32(data[i]))
    for _ in range(6):
        chk = _bech32_polymod_step(chk, 0)
    # BIP-173's constant. Witness version 0 is bech32, not bech32m.
    chk ^= 1

    var charset = BECH32_CHARSET.as_bytes()
    var pos = 0
    for i in range(HRP_LEN):
        out[pos] = hrp[i]
        pos += 1
    out[pos] = 0x31  # "1"
    pos += 1
    for i in range(33):
        out[pos] = charset[Int(data[i])]
        pos += 1
    for i in range(6):
        out[pos] = charset[Int((chk >> UInt32(5 * (5 - i))) & 31)]
        pos += 1
    return pos


# ----------------------------------------------------------- base58check


def _base58check21_into[
    backend: Int = Backend.AUTO
](payload: Array[UInt8, 21], mut out: AddrBuf) -> Int:
    """Base58Check for a 21-byte payload — a version byte and a HASH160.

    Long division by 58 over the 25-byte number. Twenty-five bytes is at most
    35 base58 digits, so the accumulator is fixed at 35.
    """
    var full = Array[UInt8, 25](uninitialized=True)
    for i in range(21):
        full[i] = payload[i]
    var check = _sha256d_prefix4[backend](payload)
    for i in range(4):
        full[21 + i] = check[i]

    var zeros = 0
    while zeros < 25 and full[zeros] == 0:
        zeros += 1

    comptime CAP = 35
    var digits = Array[UInt8, CAP](fill=0)
    var length = 0
    for i in range(zeros, 25):
        var carry = Int(full[i])
        var j = 0
        while j < length or carry != 0:
            carry += 256 * Int(digits[CAP - 1 - j])
            digits[CAP - 1 - j] = UInt8(carry % 58)
            carry //= 58
            j += 1
        length = j

    var alpha = B58_ALPHABET.as_bytes()
    var pos = 0
    for _ in range(zeros):
        out[pos] = 0x31  # a leading zero byte encodes as "1"
        pos += 1
    for i in range(CAP - length, CAP):
        out[pos] = alpha[Int(digits[i])]
        pos += 1
    return pos


def p2pkh_into[
    backend: Int = Backend.AUTO
](h: Hash160, version: UInt8, mut out: AddrBuf) -> Int:
    var payload = Array[UInt8, 21](uninitialized=True)
    payload[0] = version
    for i in range(H160_LEN):
        payload[1 + i] = h[i]
    return _base58check21_into[backend](payload, out)


def p2sh_p2wpkh_into[
    backend: Int = Backend.AUTO
](h: Hash160, version: UInt8, mut out: AddrBuf) -> Int:
    """The address commits to the hash of the redeem script, not of the key."""
    var redeem = Array[UInt8, 22](uninitialized=True)
    redeem[0] = 0x00
    redeem[1] = 0x14
    for i in range(H160_LEN):
        redeem[2 + i] = h[i]

    var rh = hash160_into[backend](redeem)
    var payload = Array[UInt8, 21](uninitialized=True)
    payload[0] = version
    for i in range(H160_LEN):
        payload[1 + i] = rh[i]
    return _base58check21_into[backend](payload, out)


# ---------------------------------------------------------------- matching


@always_inline
def _lower(c: UInt8) -> UInt8:
    return c + 32 if c >= 0x41 and c <= 0x5A else c


def contains(
    hay: AddrBuf,
    hay_len: Int,
    needle: Array[UInt8, 32],
    needle_len: Int,
    from_pos: Int,
    fold_case: Bool,
) -> Bool:
    """Whether `needle` appears in `hay[from_pos:hay_len]`.

    `from_pos` skips the fixed prefix every address of a kind shares — there is
    no point scanning the `bc1q` that all 42 characters of every P2WPKH address
    begin with, and reporting a "match" there would be a lie.

    Naive scan on purpose: the needle is a handful of characters and the
    haystack is at most 42, so a real substring algorithm would cost more in
    setup than it saves.
    """
    if needle_len == 0:
        return True
    if needle_len > hay_len - from_pos:
        return False
    for start in range(from_pos, hay_len - needle_len + 1):
        var ok = True
        for j in range(needle_len):
            var a = hay[start + j]
            var b = needle[j]
            if fold_case:
                a = _lower(a)
                b = _lower(b)
            if a != b:
                ok = False
                break
        if ok:
            return True
    return False


def starts_at(
    hay: AddrBuf,
    hay_len: Int,
    needle: Array[UInt8, 32],
    needle_len: Int,
    at: Int,
    fold_case: Bool,
) -> Bool:
    """Whether `needle` sits exactly at `hay[at:]` — prefix mode."""
    if needle_len > hay_len - at:
        return False
    for j in range(needle_len):
        var a = hay[at + j]
        var b = needle[j]
        if fold_case:
            a = _lower(a)
            b = _lower(b)
        if a != b:
            return False
    return True
