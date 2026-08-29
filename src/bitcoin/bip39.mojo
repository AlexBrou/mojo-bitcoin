"""BIP-39: entropy <-> mnemonic, and mnemonic -> seed.

```mojo
var wl = Wordlist()
var m = generate_mnemonic(wl, 12)          # from the kernel CSPRNG
var seed = mnemonic_to_seed(m, "")         # 64 bytes, feeds BIP-32
```

Entropy always comes from `rng.random_bytes`, which is `getentropy(2)`. There
is no way to ask this module for a mnemonic from a user-supplied seed integer,
because that is the shape of API that produces reproducible — and therefore
sweepable — wallets. `mnemonic_from_entropy` exists for the test vectors and
says so.

**English only.** BIP-39 requires the mnemonic and passphrase to be NFKD
normalized before hashing. For the English list every word is ASCII, where NFKD
is the identity, so no normalizer is needed. A non-ASCII *passphrase* is passed
through as given: if you use one, normalize it yourself before calling, or the
seed will not match another wallet's.
"""

from sha256 import sha256

from .rng import random_bytes
from .scrub import scrub_list, scrub_u8
from .sha512 import pbkdf2_hmac_sha512
from .wordlist import Wordlist, WORD_COUNT

# BIP-39 fixes the work factor and the salt prefix. They are not tunable: a
# different value produces a seed no other wallet will agree with.
comptime PBKDF2_ROUNDS = 2048
comptime SEED_LEN = 64
comptime SALT_PREFIX = "mnemonic"


def entropy_bits_for(word_count: Int) raises -> Int:
    """The entropy size a given mnemonic length carries.

    Each word is 11 bits, and one bit in 33 is checksum, so 12 words is 128
    bits of entropy plus 4 of checksum. Only the five multiples of three
    between 12 and 24 are legal.
    """
    if word_count == 12:
        return 128
    if word_count == 15:
        return 160
    if word_count == 18:
        return 192
    if word_count == 21:
        return 224
    if word_count == 24:
        return 256
    raise Error(
        "a BIP-39 mnemonic is 12, 15, 18, 21 or 24 words, not "
        + String(word_count)
    )


def generate_mnemonic(wl: Wordlist, word_count: Int = 12) raises -> String:
    """A fresh mnemonic, with entropy from the kernel CSPRNG.

    12 words is 128 bits and 24 is 256. Both are far beyond brute force; 24 is
    the convention for cold storage mostly because it matches the 256-bit
    security of the curve.
    """
    var bits = entropy_bits_for(word_count)
    var entropy = random_bytes(bits // 8)
    var m = mnemonic_from_entropy(wl, entropy)
    scrub_list(entropy)
    return m^


def mnemonic_from_entropy(
    wl: Wordlist, entropy: Span[UInt8, _]
) raises -> String:
    """Encode existing entropy as a mnemonic.

    Only for reproducing test vectors and for re-encoding entropy that already
    came from `random_bytes`. Do not feed this anything you generated yourself
    — the mnemonic is exactly as guessable as its input.
    """
    var n = len(entropy)
    if n != 16 and n != 20 and n != 24 and n != 28 and n != 32:
        raise Error(
            "entropy must be 16, 20, 24, 28 or 32 bytes, got " + String(n)
        )

    # The checksum is the leading ENT/32 bits of SHA256(entropy), appended to
    # the entropy before it is cut into 11-bit words.
    var check = sha256(entropy)
    var check_bits = n * 8 // 32
    var total_bits = n * 8 + check_bits

    var words = List[String](capacity=total_bits // 11)
    var acc: UInt32 = 0
    var have = 0
    var emitted = 0
    for i in range(n + 1):
        var byte = check[0] if i == n else entropy[i]
        acc = (acc << 8) | UInt32(byte)
        have += 8
        while have >= 11 and emitted * 11 < total_bits:
            have -= 11
            words.append(wl.word(Int((acc >> UInt32(have)) & 0x7FF)))
            emitted += 1

    var out = String()
    for i in range(len(words)):
        if i != 0:
            out += " "
        out += words[i]
    return out^


def mnemonic_to_entropy(
    wl: Wordlist, mnemonic: StringSlice
) raises -> List[UInt8]:
    """Decode a mnemonic back to its entropy, verifying the checksum.

    Raises on an unknown word or a bad checksum, which together are what makes
    a typo in a written-down phrase detectable.
    """
    var words = List[String]()
    for part in mnemonic.split(" "):
        var w = String(String(part).strip())
        if w.byte_length() != 0:
            words.append(w^)

    var bits = entropy_bits_for(len(words))
    var n = bits // 8
    var check_bits = bits // 32

    var buf = List[UInt8](length=n + 1, fill=0)
    var acc: UInt32 = 0
    var have = 0
    var pos = 0
    for i in range(len(words)):
        var idx = wl.index_of(words[i])
        if idx < 0:
            raise Error("'" + words[i] + "' is not in the BIP-39 wordlist")
        acc = (acc << 11) | UInt32(idx)
        have += 11
        while have >= 8:
            have -= 8
            buf[pos] = UInt8((acc >> UInt32(have)) & 0xFF)
            pos += 1

    # The trailing `check_bits` bits are the checksum, left-aligned in the
    # final byte.
    var got = UInt8((acc << UInt32(8 - have)) & 0xFF) if have != 0 else buf[n]
    if have != 0:
        got = UInt8((acc << UInt32(8 - have)) & 0xFF)

    var entropy = List[UInt8](capacity=n)
    for i in range(n):
        entropy.append(buf[i])

    var want = sha256(entropy)[0]
    var mask = UInt8((0xFF << (8 - check_bits)) & 0xFF)
    if (got & mask) != (want & mask):
        scrub_list(entropy)
        raise Error("mnemonic checksum is wrong — check for a mistyped word")
    return entropy^


def validate_mnemonic(wl: Wordlist, mnemonic: StringSlice) -> Bool:
    """Whether the words and the checksum are both good."""
    try:
        var e = mnemonic_to_entropy(wl, mnemonic)
        scrub_list(e)
        return True
    except:
        return False


def mnemonic_to_seed(
    mnemonic: StringSlice, passphrase: StringSlice = ""
) raises -> List[UInt8]:
    """The 64-byte BIP-39 seed.

    PBKDF2-HMAC-SHA512 over the mnemonic, salted with "mnemonic" + passphrase,
    2048 rounds. Note what this does *not* do: it never looks at the wordlist,
    and it never checks the checksum. That is BIP-39 as specified — any string
    at all produces a seed, which is what makes the optional passphrase a
    plausible-deniability feature and also what makes a typo silently generate
    a different, empty wallet. Call `validate_mnemonic` first.
    """
    var salt = String(SALT_PREFIX)
    salt += String(passphrase)
    return pbkdf2_hmac_sha512(
        mnemonic.as_bytes(), salt.as_bytes(), PBKDF2_ROUNDS, SEED_LEN
    )
