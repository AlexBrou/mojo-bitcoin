"""Base58Check and Bech32 — how bytes become something you can paste.

Both are here rather than in `address.mojo` because both are also needed for
things that are not addresses: Base58Check for WIF private keys and extended
keys, Bech32 for the checksum arithmetic the vanity kernel reuses.

The GPU kernel does not call any of this. It cannot — every function here
allocates. `vanity_gpu.mojo` carries fixed-size reimplementations that produce
byte-for-byte identical output, and `tests/test_gpu_encoding.mojo` checks the
two against each other.
"""

from sha256 import sha256

comptime B58_ALPHABET = (
    "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
)
comptime BECH32_CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"


# ------------------------------------------------------------- base58check


def sha256d(data: Span[UInt8, _]) -> List[UInt8]:
    """SHA-256 applied twice — Bitcoin's checksum and txid hash."""
    var first = sha256(data)
    var second = sha256(first)
    var out = List[UInt8](capacity=32)
    for i in range(32):
        out.append(second[i])
    return out^


def base58_encode(data: Span[UInt8, _]) -> String:
    """Plain Base58, no checksum.

    Long division by 58 over the whole number, which is O(n^2) in the input
    length. That is fine for the 21- to 82-byte payloads Bitcoin uses and would
    not be for anything larger.
    """
    var n = len(data)
    # Leading zero bytes are not part of the number, and each becomes a '1'.
    var zeros = 0
    while zeros < n and data[zeros] == 0:
        zeros += 1

    # Worst case log(256)/log(58) ~= 1.365 digits per byte.
    var size = (n - zeros) * 138 // 100 + 1
    var digits = List[UInt8](length=size, fill=0)
    var length = 0

    for i in range(zeros, n):
        var carry = Int(data[i])
        var j = 0
        # Walk the accumulator from its least significant end.
        while j < length or carry != 0:
            carry += 256 * Int(digits[size - 1 - j])
            digits[size - 1 - j] = UInt8(carry % 58)
            carry //= 58
            j += 1
        length = j

    var out = String()
    for _ in range(zeros):
        out += "1"
    for i in range(size - length, size):
        out += B58_ALPHABET[byte=Int(digits[i])]
    return out^


def base58_decode(s: StringSlice) raises -> List[UInt8]:
    """Inverse of `base58_encode`. Raises on a character outside the alphabet.
    """
    var b = s.as_bytes()
    var n = len(b)
    var zeros = 0
    while zeros < n and b[zeros] == 0x31:  # "1"
        zeros += 1

    var size = (n - zeros) * 733 // 1000 + 1  # log(58)/log(256) ~= 0.733
    var acc = List[UInt8](length=size, fill=0)
    var length = 0

    for i in range(zeros, n):
        var carry = _b58_value(b[i])
        var j = 0
        while j < length or carry != 0:
            carry += 58 * Int(acc[size - 1 - j])
            acc[size - 1 - j] = UInt8(carry & 0xFF)
            carry >>= 8
            j += 1
        length = j

    var out = List[UInt8](capacity=zeros + length)
    for _ in range(zeros):
        out.append(0)
    for i in range(size - length, size):
        out.append(acc[i])
    return out^


def _b58_value(c: UInt8) raises -> Int:
    var alpha = B58_ALPHABET.as_bytes()
    for i in range(58):
        if alpha[i] == c:
            return i
    raise Error("character is not in the base58 alphabet")


def base58check_encode(payload: Span[UInt8, _]) -> String:
    """`payload || first four bytes of SHA256d(payload)`, in Base58."""
    var full = List[UInt8](capacity=len(payload) + 4)
    for i in range(len(payload)):
        full.append(payload[i])
    var check = sha256d(payload)
    for i in range(4):
        full.append(check[i])
    return base58_encode(full)


def base58check_decode(s: StringSlice) raises -> List[UInt8]:
    """Inverse of `base58check_encode`. Raises when the checksum disagrees."""
    var full = base58_decode(s)
    if len(full) < 4:
        raise Error("base58check string is too short to hold a checksum")
    var payload = List[UInt8](capacity=len(full) - 4)
    for i in range(len(full) - 4):
        payload.append(full[i])
    var check = sha256d(payload)
    for i in range(4):
        if full[len(full) - 4 + i] != check[i]:
            raise Error("base58check checksum mismatch")
    return payload^


# ------------------------------------------------------------------ bech32


struct Bech32Variant:
    """The final constant is all that separates the two encodings.

    BIP-173 (`BECH32`) is used by witness version 0 — the `bc1q...` addresses
    this library generates. BIP-350 (`BECH32M`) is used by version 1 and above,
    which is Taproot.
    """

    comptime BECH32: UInt32 = 1
    comptime BECH32M: UInt32 = 0x2BC830A3


def _polymod(values: Span[UInt8, _]) -> UInt32:
    """BIP-173's checksum step: a BCH code over GF(32)."""
    comptime GEN = [
        UInt32(0x3B6A57B2),
        UInt32(0x26508E6D),
        UInt32(0x1EA119FA),
        UInt32(0x3D4233DD),
        UInt32(0x2A1462B3),
    ]
    var gen = materialize[GEN]()
    var chk: UInt32 = 1
    for i in range(len(values)):
        var top = chk >> 25
        chk = ((chk & 0x1FFFFFF) << 5) ^ UInt32(values[i])
        for j in range(5):
            if (top >> UInt32(j)) & 1 != 0:
                chk ^= gen[j]
    return chk


def _hrp_expand(hrp: StringSlice) -> List[UInt8]:
    """The human-readable part enters the checksum as high bits, a zero, then
    low bits."""
    var b = hrp.as_bytes()
    var out = List[UInt8](capacity=len(b) * 2 + 1)
    for i in range(len(b)):
        out.append(b[i] >> 5)
    out.append(0)
    for i in range(len(b)):
        out.append(b[i] & 31)
    return out^


def convert_bits[
    frm: Int, to: Int, pad: Bool
](data: Span[UInt8, _]) raises -> List[UInt8]:
    """Regroup a byte string from `frm`-bit to `to`-bit groups.

    Bech32 uses 8 -> 5 to encode and 5 -> 8 to decode. Decoding must not pad,
    and must reject a non-zero remainder — that check is what stops a malleable
    address from round-tripping.
    """
    var acc: UInt32 = 0
    var bits: Int = 0
    var out = List[UInt8]()
    comptime maxv: UInt32 = UInt32((1 << to) - 1)
    for i in range(len(data)):
        var v = UInt32(data[i])
        if (v >> UInt32(frm)) != 0:
            raise Error("value does not fit in the source group size")
        acc = (acc << UInt32(frm)) | v
        bits += frm
        while bits >= to:
            bits -= to
            out.append(UInt8((acc >> UInt32(bits)) & maxv))
    if pad:
        if bits > 0:
            out.append(UInt8((acc << UInt32(to - bits)) & maxv))
    elif bits >= frm or ((acc << UInt32(to - bits)) & maxv) != 0:
        raise Error("invalid padding in bit conversion")
    return out^


def bech32_encode(
    hrp: StringSlice, data: Span[UInt8, _], variant: UInt32
) -> String:
    """`hrp` + "1" + the data part + a six-character checksum."""
    var values = _hrp_expand(hrp)
    for i in range(len(data)):
        values.append(data[i])
    for _ in range(6):
        values.append(0)
    var polymod = _polymod(values) ^ variant

    var out = String(hrp)
    out += "1"
    for i in range(len(data)):
        out += BECH32_CHARSET[byte=Int(data[i])]
    for i in range(6):
        out += BECH32_CHARSET[byte=Int((polymod >> UInt32(5 * (5 - i))) & 31)]
    return out^


def bech32_decode(s: StringSlice) raises -> Tuple[String, List[UInt8], UInt32]:
    """Returns (hrp, 5-bit data, variant). Raises on any malformed input.

    Rejects mixed case, which BIP-173 requires: the checksum is defined over
    the lowercase form, so accepting a mixed-case string would accept strings
    that are not valid addresses.
    """
    var b = s.as_bytes()
    var has_lower = False
    var has_upper = False
    for i in range(len(b)):
        var c = b[i]
        if c < 33 or c > 126:
            raise Error("bech32 string has a character outside the ASCII range")
        if c >= 0x61 and c <= 0x7A:  # a-z
            has_lower = True
        if c >= 0x41 and c <= 0x5A:  # A-Z
            has_upper = True
    if has_lower and has_upper:
        raise Error("bech32 string mixes upper and lower case")

    var lower = String(s).lower()
    var lb = lower.as_bytes()
    var sep = -1
    for i in range(len(lb)):
        if lb[i] == 0x31:  # the separator "1"
            sep = i
    if sep < 1 or sep + 7 > len(lb) or len(lb) > 90:
        raise Error("bech32 string has no usable separator")

    var hrp = String(lower[byte=0:sep])
    var data = List[UInt8]()
    var charset = BECH32_CHARSET.as_bytes()
    for i in range(sep + 1, len(lb)):
        var v = -1
        for j in range(32):
            if charset[j] == lb[i]:
                v = j
        if v < 0:
            raise Error("bech32 string has a character outside the charset")
        data.append(UInt8(v))

    var values = _hrp_expand(hrp)
    for i in range(len(data)):
        values.append(data[i])
    var chk = _polymod(values)
    var variant: UInt32
    if chk == Bech32Variant.BECH32:
        variant = Bech32Variant.BECH32
    elif chk == Bech32Variant.BECH32M:
        variant = Bech32Variant.BECH32M
    else:
        raise Error("bech32 checksum mismatch")

    var payload = List[UInt8](capacity=len(data) - 6)
    for i in range(len(data) - 6):
        payload.append(data[i])
    return (hrp^, payload^, variant)
