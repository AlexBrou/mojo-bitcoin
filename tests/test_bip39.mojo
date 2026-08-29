"""BIP-39, against the Trezor English vectors."""

from std.testing import (
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
    TestSuite,
)

from bitcoin.bip39 import (
    entropy_bits_for,
    generate_mnemonic,
    mnemonic_from_entropy,
    mnemonic_to_entropy,
    mnemonic_to_seed,
    validate_mnemonic,
)
from bitcoin.bip32 import ExtendedPrivkey
from bitcoin.address import Network
from bitcoin.wordlist import WORD_COUNT, Wordlist, _WORDS
from secp256k1.api import Secp256k1
from secp256k1.util import bytes_to_hex, hex_to_bytes
from tests.vec import rows_for, unmangle


def test_wordlist() raises:
    var wl = Wordlist()
    assert_equal(len(wl.words), WORD_COUNT)
    assert_equal(wl.word(0), "abandon")
    assert_equal(wl.word(WORD_COUNT - 1), "zoo")
    # Sorted, which is what index_of's binary search depends on.
    for i in range(1, WORD_COUNT):
        assert_true(wl.words[i - 1] < wl.words[i])
    for i in range(WORD_COUNT):
        assert_equal(wl.index_of(wl.words[i]), i)
    assert_equal(wl.index_of("notaword"), -1)


def test_wordlist_stays_under_the_split_bug_threshold() raises:
    """The wordlist is the only string here big enough to worry about.

    Mojo's `String.find` mis-reports a single-byte match past 65536 bytes and
    `String.split` is built on it, so a separator string over that size comes
    back silently cut into pieces. The English list is 13 KB, nowhere near it —
    but adding a second language to the same constant would be, and the failure
    would look like a corrupted wordlist rather than a stdlib bug. This fails
    first instead. See tools/mojo_memchr_bug_repro.mojo.
    """
    assert_true(_WORDS.byte_length() < 60000)
    # And the parse really does come out whole.
    var wl = Wordlist()
    assert_equal(len(wl.words), WORD_COUNT)
    assert_equal(wl.words[WORD_COUNT - 1], "zoo")


def test_entropy_to_mnemonic() raises:
    var wl = Wordlist()
    for r in rows_for("bip39.txt", "B39"):
        var entropy = hex_to_bytes(r.arg(0))
        assert_equal(mnemonic_from_entropy(wl, entropy), unmangle(r.arg(1)))


def test_mnemonic_to_entropy() raises:
    var wl = Wordlist()
    for r in rows_for("bip39.txt", "B39"):
        var m = unmangle(r.arg(1))
        assert_equal(bytes_to_hex(mnemonic_to_entropy(wl, m)), r.arg(0))


def test_mnemonic_to_seed() raises:
    """The vectors use the passphrase "TREZOR"."""
    for r in rows_for("bip39.txt", "B39"):
        var m = unmangle(r.arg(1))
        assert_equal(bytes_to_hex(mnemonic_to_seed(m, "TREZOR")), r.arg(2))


def test_seed_to_master_key() raises:
    """The full chain: mnemonic -> seed -> BIP-32 root xprv."""
    var ctx = Secp256k1()
    var net = Network.mainnet()
    for r in rows_for("bip39.txt", "B39"):
        var seed = mnemonic_to_seed(unmangle(r.arg(1)), "TREZOR")
        var m = ExtendedPrivkey.from_seed(seed)
        assert_equal(m.serialize(ctx, net.xprv, True), r.arg(3))


def test_generated_mnemonics_validate() raises:
    """Round-trip fresh entropy at every legal length."""
    var wl = Wordlist()
    for n in materialize[[12, 15, 18, 21, 24]]():
        for _ in range(4):
            var m = generate_mnemonic(wl, n)
            assert_true(validate_mnemonic(wl, m))
            var e = mnemonic_to_entropy(wl, m)
            assert_equal(len(e) * 8, entropy_bits_for(n))
            assert_equal(mnemonic_from_entropy(wl, e), m)


def test_generated_mnemonics_differ() raises:
    """Two calls must not agree. This is the whole point of the RNG module.

    A generator seeded from the clock, or one that forgot to call the kernel at
    all, shows up here immediately.
    """
    var wl = Wordlist()
    var seen = List[String]()
    for _ in range(16):
        var m = generate_mnemonic(wl, 12)
        for prev in seen:
            assert_true(m != prev)
        seen.append(m)


def test_bad_word_count_is_rejected() raises:
    var wl = Wordlist()
    for n in materialize[[1, 11, 13, 23, 25]]():
        with assert_raises():
            _ = generate_mnemonic(wl, n)


def test_checksum_is_enforced() raises:
    """Swapping the last word almost always breaks the checksum.

    "abandon ... about" is the canonical all-zero-entropy phrase; "abandon" in
    the final position has the wrong checksum bits.
    """
    var wl = Wordlist()
    var good = (
        "abandon abandon abandon abandon abandon abandon abandon abandon"
        " abandon abandon abandon about"
    )
    var bad = (
        "abandon abandon abandon abandon abandon abandon abandon abandon"
        " abandon abandon abandon abandon"
    )
    assert_true(validate_mnemonic(wl, good))
    assert_false(validate_mnemonic(wl, bad))
    with assert_raises():
        _ = mnemonic_to_entropy(wl, bad)


def test_unknown_word_is_rejected() raises:
    var wl = Wordlist()
    var m = (
        "abandon abandon abandon abandon abandon abandon abandon abandon"
        " abandon abandon abandon zzzzz"
    )
    assert_false(validate_mnemonic(wl, m))


def test_passphrase_changes_the_seed() raises:
    """The optional passphrase is a different wallet, not a password."""
    var m = (
        "abandon abandon abandon abandon abandon abandon abandon abandon"
        " abandon abandon abandon about"
    )
    var a = mnemonic_to_seed(m, "")
    var b = mnemonic_to_seed(m, "TREZOR")
    assert_true(bytes_to_hex(a) != bytes_to_hex(b))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
