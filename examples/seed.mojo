"""Create a seed phrase.

    ./tools/mojo.sh run examples/seed.mojo

The entropy comes from `getentropy(2)`, the kernel CSPRNG. There is no
userspace PRNG involved at any point, and no way to ask this library for a
mnemonic from a seed value you supply — that shape of API is how reproducible,
sweepable wallets get made.
"""

from bitcoin.bip39 import (
    generate_mnemonic,
    mnemonic_to_entropy,
    mnemonic_to_seed,
    validate_mnemonic,
)
from bitcoin.wordlist import Wordlist
from secp256k1.util import bytes_to_hex


def main() raises:
    # The wordlist is split once and kept, like a context object.
    var wl = Wordlist()

    # 12 words is 128 bits of entropy, 24 words is 256.
    var mnemonic = generate_mnemonic(wl, 12)
    print("12 words:", mnemonic)
    print()

    var long = generate_mnemonic(wl, 24)
    print("24 words:", long)
    print()

    # The last word carries a checksum, so a mistyped phrase is detectable.
    print("valid              :", validate_mnemonic(wl, mnemonic))
    print("one word changed   :", validate_mnemonic(wl, "abandon " + mnemonic))
    print()

    # A mnemonic is just a readable encoding of its entropy.
    print(
        "entropy behind it  :", bytes_to_hex(mnemonic_to_entropy(wl, mnemonic))
    )

    # And the seed is what BIP-32 actually consumes: 64 bytes from PBKDF2.
    print("seed (no passphrase):", bytes_to_hex(mnemonic_to_seed(mnemonic, "")))

    # An optional passphrase produces a completely different wallet from the
    # same words. It is not a password on the phrase -- there is no wrong
    # answer, just a different wallet.
    print(
        "seed (passphrase)   :",
        bytes_to_hex(mnemonic_to_seed(mnemonic, "hunter2")),
    )
