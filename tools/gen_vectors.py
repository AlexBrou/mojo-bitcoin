#!/usr/bin/env python3
"""Generate tests/vectors/*.txt.

The rule this project inherits from mojo-secp256k1: nothing is ever checked
against itself. Every expected value below comes from somewhere else --

  * OpenSSL, through hashlib, for SHA-512, HMAC, PBKDF2 and RIPEMD-160;
  * the published BIP-32, BIP-39, BIP-49, BIP-84 and BIP-173 test vectors;
  * and, for the bulk address and derivation vectors, the small pure-Python
    secp256k1 at the top of this file.

That last one is deliberately a from-scratch implementation rather than a
library binding: it shares no code with the Mojo port, so agreement between
them means something. It is also extremely slow, which does not matter for a
few hundred vectors.

Usage:  python3 tools/gen_vectors.py
Inputs: tools/data/english.txt, tools/data/bip39_vectors.json
        (tools/fetch_data.sh downloads both)
"""

import hashlib
import hmac
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(HERE, "data")
OUT = os.path.join(ROOT, "tests", "vectors")

# --------------------------------------------------------------- secp256k1

P = 2**256 - 2**32 - 977
N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8


def point_add(a, b):
    if a is None:
        return b
    if b is None:
        return a
    if a[0] == b[0] and (a[1] + b[1]) % P == 0:
        return None
    if a == b:
        lam = 3 * a[0] * a[0] * pow(2 * a[1], P - 2, P) % P
    else:
        lam = (b[1] - a[1]) * pow(b[0] - a[0], P - 2, P) % P
    x = (lam * lam - a[0] - b[0]) % P
    return (x, (lam * (a[0] - x) - a[1]) % P)


def point_mul(k, p=(GX, GY)):
    r = None
    while k:
        if k & 1:
            r = point_add(r, p)
        p = point_add(p, p)
        k >>= 1
    return r


def ser33(p):
    return bytes([2 + (p[1] & 1)]) + p[0].to_bytes(32, "big")


# ---------------------------------------------------------------- encoding

B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
BECH32 = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"


def h160(b):
    return hashlib.new("ripemd160", hashlib.sha256(b).digest()).digest()


def b58encode(b):
    n = int.from_bytes(b, "big")
    s = ""
    while n:
        n, r = divmod(n, 58)
        s = B58[r] + s
    return "1" * (len(b) - len(b.lstrip(b"\0"))) + s


def b58check(b):
    return b58encode(b + hashlib.sha256(hashlib.sha256(b).digest()).digest()[:4])


def bech32_polymod(values):
    gen = [0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3]
    chk = 1
    for v in values:
        top = chk >> 25
        chk = ((chk & 0x1FFFFFF) << 5) ^ v
        for i in range(5):
            chk ^= gen[i] if ((top >> i) & 1) else 0
    return chk


def bech32_encode(hrp, data, const=1):
    values = [ord(c) >> 5 for c in hrp] + [0] + [ord(c) & 31 for c in hrp] + data
    polymod = bech32_polymod(values + [0] * 6) ^ const
    return hrp + "1" + "".join(
        BECH32[d] for d in data + [(polymod >> 5 * (5 - i)) & 31 for i in range(6)]
    )


def convertbits(data, frm, to, pad=True):
    acc, bits, out = 0, 0, []
    for v in data:
        acc = (acc << frm) | v
        bits += frm
        while bits >= to:
            bits -= to
            out.append((acc >> bits) & ((1 << to) - 1))
    if pad and bits:
        out.append((acc << (to - bits)) & ((1 << to) - 1))
    return out


def p2wpkh(pub, hrp="bc"):
    return bech32_encode(hrp, [0] + convertbits(h160(pub), 8, 5))


def p2pkh(pub, ver=0x00):
    return b58check(bytes([ver]) + h160(pub))


def p2sh_p2wpkh(pub, ver=0x05):
    return b58check(bytes([ver]) + h160(b"\x00\x14" + h160(pub)))


def wif(key, ver=0x80):
    return b58check(bytes([ver]) + key + b"\x01")


# -------------------------------------------------------------- bip32/39

HARD = 0x80000000


def master(seed):
    i = hmac.new(b"Bitcoin seed", seed, hashlib.sha512).digest()
    return i[:32], i[32:]


def ckd(key, cc, index):
    if index >= HARD:
        data = b"\x00" + key
    else:
        data = ser33(point_mul(int.from_bytes(key, "big")))
    i = hmac.new(cc, data + index.to_bytes(4, "big"), hashlib.sha512).digest()
    k = (int.from_bytes(i[:32], "big") + int.from_bytes(key, "big")) % N
    return k.to_bytes(32, "big"), i[32:]


def parse_path(path):
    out = []
    for part in path.split("/")[1:]:
        if part.endswith(("'", "h", "H")):
            out.append(int(part[:-1]) + HARD)
        else:
            out.append(int(part))
    return out


def derive(seed, path):
    key, cc = master(seed)
    depth, fpr, childn = 0, 0, 0
    for i in parse_path(path):
        fpr = int.from_bytes(h160(ser33(point_mul(int.from_bytes(key, "big"))))[:4], "big")
        key, cc = ckd(key, cc, i)
        depth += 1
        childn = i
    return key, cc, depth, fpr, childn


def xkey(version, depth, fpr, childn, cc, key, private):
    body = (
        version.to_bytes(4, "big")
        + bytes([depth])
        + fpr.to_bytes(4, "big")
        + childn.to_bytes(4, "big")
        + cc
        + ((b"\x00" + key) if private else ser33(point_mul(int.from_bytes(key, "big"))))
    )
    return b58check(body)


XPRV, XPUB = 0x0488ADE4, 0x0488B21E
ZPRV, ZPUB = 0x04B2430C, 0x04B24746


def mnemonic_to_seed(m, passphrase=""):
    return hashlib.pbkdf2_hmac("sha512", m.encode(), ("mnemonic" + passphrase).encode(), 2048, 64)


# ------------------------------------------------------------------ output

rnd = random.Random(20090103)  # the genesis block date; any fixed seed will do


# Mojo's `String.find` returns a phantom match for a single-byte needle past
# 65536 bytes, reporting the index mod 65536, and `String.split` is built on
# it. A vector line over 64 KiB is therefore delivered as several lines with
# the columns shifted -- no error, no bytes lost, and it reads like a hash bug
# rather than a parser bug. See tools/mojo_memchr_bug_repro.mojo.
#
# Vector lines are kept well under the limit, and `write` refuses to emit one
# that is not. Anything needing a megabyte-scale input belongs in the test as
# code, not in a vector file.
MAX_LINE = 60000


def write(name, lines, header):
    for line in lines:
        if len(line) > MAX_LINE:
            raise SystemExit(
                f"{name}: a vector line is {len(line)} bytes, over the "
                f"{MAX_LINE} limit Mojo's String.split can carry intact"
            )
    path = os.path.join(OUT, name)
    with open(path, "w") as f:
        f.write("# " + header + "\n")
        f.write("# Generated by tools/gen_vectors.py. Do not edit by hand.\n")
        for line in lines:
            f.write(line + "\n")
    print(f"  {name}: {len(lines)} vectors")


def gen_sha512():
    out = []
    for n in list(range(0, 20)) + [55, 56, 63, 64, 111, 112, 113, 127, 128, 129, 200, 1000]:
        msg = bytes(rnd.randrange(256) for _ in range(n))
        out.append(f"SHA512 {msg.hex()} {hashlib.sha512(msg).hexdigest()}")
    for klen, mlen in [(0, 0), (1, 1), (20, 8), (64, 20), (128, 50), (129, 100), (200, 3)]:
        k = bytes(rnd.randrange(256) for _ in range(klen))
        m = bytes(rnd.randrange(256) for _ in range(mlen))
        out.append(f"HMAC512 {k.hex()} {m.hex()} {hmac.new(k, m, hashlib.sha512).hexdigest()}")
    for pw, salt, it, dk in [
        (b"password", b"salt", 1, 64),
        (b"password", b"salt", 2, 64),
        (b"password", b"salt", 4096, 64),
        (b"passwordPASSWORDpassword", b"saltSALTsaltSALTsaltSALTsaltSALTsalt", 4096, 100),
        (b"", b"salt", 1024, 32),
        (b"mnemonic", b"salt", 2048, 64),
    ]:
        d = hashlib.pbkdf2_hmac("sha512", pw, salt, it, dk)
        out.append(f"PBKDF2 {pw.hex()} {salt.hex()} {it} {dk} {d.hex()}")
    write("sha512.txt", out, "SHA-512, HMAC-SHA512 and PBKDF2-HMAC-SHA512, from OpenSSL via hashlib.")


def gen_ripemd160():
    out = []
    # The standard set from the RIPEMD-160 paper.
    for s in ["", "a", "abc", "message digest", "abcdefghijklmnopqrstuvwxyz",
              "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
              "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
              "1234567890" * 8]:
        b = s.encode()
        out.append(f"RMD {b.hex()} {hashlib.new('ripemd160', b).hexdigest()}")
    for n in list(range(0, 16)) + [55, 56, 63, 64, 65, 119, 120, 128, 500]:
        m = bytes(rnd.randrange(256) for _ in range(n))
        out.append(f"RMD {m.hex()} {hashlib.new('ripemd160', m).hexdigest()}")
    write("ripemd160.txt", out, "RIPEMD-160, from OpenSSL via hashlib, plus the vectors from the paper.")


def gen_encoding():
    out = []
    for n in [1, 20, 21, 25, 32, 78]:
        for _ in range(4):
            b = bytes(rnd.randrange(256) for _ in range(n))
            out.append(f"B58 {b.hex()} {b58encode(b)}")
            out.append(f"B58CHECK {b.hex()} {b58check(b)}")
    for lead in range(1, 4):
        b = b"\x00" * lead + bytes(rnd.randrange(256) for _ in range(10))
        out.append(f"B58 {b.hex()} {b58encode(b)}")
        out.append(f"B58CHECK {b.hex()} {b58check(b)}")
    # BIP-173's own valid strings, checksum only.
    for s in ["A12UEL5L", "a12uel5l",
              "an83characterlonghumanreadablepartthatcontainsthenumber1andtheexcludedcharactersbio1tt5tgs",
              "abcdef1qpzry9x8gf2tvdw0s3jn54khce6mua7lmqqqxw",
              "?1ezyfcl"]:
        out.append(f"BECH32OK {s}")
    # BIP-173's invalid strings. Each must be rejected.
    for s, why in [("A1G7SGD8", "invalid_checksum"), ("10a06t8", "too_short_hrp"),
                   ("1qzzfhee", "empty_hrp"), ("li1dgmt3", "too_short_checksum"),
                   ("A12UeL5L", "mixed_case"), ("x1b4n0q5v", "invalid_char")]:
        out.append(f"BECH32BAD {s} {why}")
    write("encoding.txt", out, "Base58, Base58Check and Bech32, plus the BIP-173 checksum vectors.")


def gen_bip39():
    vectors = json.load(open(os.path.join(DATA, "bip39_vectors.json")))["english"]
    out = []
    for entropy, mnem, seed, xprv in vectors:
        # The vector loader splits fields on spaces, so the mnemonic travels
        # with underscores and the test puts the spaces back.
        out.append(f"B39 {entropy} {mnem.replace(' ', '_')} {seed} {xprv}")
    write("bip39.txt", out,
          "The Trezor BIP-39 English vectors. Fields: entropy, mnemonic "
          "(underscores for spaces), seed with the passphrase \"TREZOR\", root xprv.")


def gen_bip32():
    # The four published BIP-32 test vectors, every chain in each.
    seeds = [
        ("000102030405060708090a0b0c0d0e0f",
         ["m", "m/0'", "m/0'/1", "m/0'/1/2'", "m/0'/1/2'/2", "m/0'/1/2'/2/1000000000"]),
        ("fffcf9f6f3f0edeae7e4e1dedbd8d5d2cfccc9c6c3c0bdbab7b4b1aeaba8a5a29f9c999693908d8a8784817e7b7875726f6c696663605d5a5754514e4b484542",
         ["m", "m/0", "m/0/2147483647'", "m/0/2147483647'/1",
          "m/0/2147483647'/1/2147483646'", "m/0/2147483647'/1/2147483646'/2"]),
        ("4b381541583be4423346c643850da4b320e46a87ae3d2a4e6da11eba819cd4acba45d239319ac14f863b8d5ab5a0d0c64d2e8a1e7d1457df2e5a3c51c73235be",
         ["m", "m/0'"]),
        ("3ddd5602285899a946114506157c7997e5444528f3003f6134712147db19b678",
         ["m", "m/0'", "m/0'/1'"]),
    ]
    out = []
    for seed_hex, paths in seeds:
        seed = bytes.fromhex(seed_hex)
        for path in paths:
            key, cc, depth, fpr, childn = derive(seed, path)
            out.append(
                f"B32 {seed_hex} {path} "
                f"{xkey(XPRV, depth, fpr, childn, cc, key, True)} "
                f"{xkey(XPUB, depth, fpr, childn, cc, key, False)} "
                f"{key.hex()} {cc.hex()}"
            )
    write("bip32.txt", out,
          "The published BIP-32 test vectors. Fields: seed, path, xprv, xpub, key, chain code.")


def gen_address():
    out = []
    # BIP-84's own vectors, and the equivalent BIP-49 wrapped-segwit ones.
    m84 = "abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about"
    seed = mnemonic_to_seed(m84)
    for path in ["m/84'/0'/0'/0/0", "m/84'/0'/0'/0/1", "m/84'/0'/0'/1/0"]:
        key, cc, depth, fpr, childn = derive(seed, path)
        pub = ser33(point_mul(int.from_bytes(key, "big")))
        out.append(
            f"ADDR {pub.hex()} {p2pkh(pub)} {p2sh_p2wpkh(pub)} {p2wpkh(pub)} {wif(key)}"
        )
    for _ in range(24):
        k = rnd.randrange(1, N)
        pub = ser33(point_mul(k))
        kb = k.to_bytes(32, "big")
        out.append(
            f"ADDR {pub.hex()} {p2pkh(pub)} {p2sh_p2wpkh(pub)} {p2wpkh(pub)} {wif(kb)}"
        )
    # Testnet, to catch a hard-coded mainnet version byte.
    for _ in range(4):
        k = rnd.randrange(1, N)
        pub = ser33(point_mul(k))
        kb = k.to_bytes(32, "big")
        out.append(
            f"TADDR {pub.hex()} {p2pkh(pub, 0x6F)} {p2sh_p2wpkh(pub, 0xC4)} "
            f"{p2wpkh(pub, 'tb')} {wif(kb, 0xEF)}"
        )
    out.append(f"H160 {b''.hex()} {h160(b'').hex()}")
    for n in [1, 33, 65, 100]:
        b = bytes(rnd.randrange(256) for _ in range(n))
        out.append(f"H160 {b.hex()} {h160(b).hex()}")
    write("address.txt", out,
          "Addresses and WIF. ADDR fields: pubkey, p2pkh, p2sh-p2wpkh, p2wpkh, wif. "
          "TADDR is the same on testnet.")


def gen_vanity():
    """The exact sequence the search walks, so the fast path can be checked."""
    m = "abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about"
    seed = mnemonic_to_seed(m)
    key, cc, _, _, _ = derive(seed, "m/84'/0'/0'/0")
    out = [f"CHAIN {m.replace(' ', '_')} m/84'/0'/0'/0 {key.hex()} {cc.hex()}"]
    for i in range(64):
        ck, _ = ckd(key, cc, i)
        pub = ser33(point_mul(int.from_bytes(ck, "big")))
        out.append(
            f"CHILD {i} {ck.hex()} {p2wpkh(pub)} {p2pkh(pub)} {p2sh_p2wpkh(pub)}"
        )
    write("vanity.txt", out,
          "The first 64 children of m/84'/0'/0'/0 for the all-abandon mnemonic. "
          "CHILD fields: index, secret, p2wpkh, p2pkh, p2sh-p2wpkh.")


# ------------------------------------------------------------ QSB pinning


def recover_pubkey(r, s, z, recid):
    """ECDSA public key recovery, from scratch.

    Q = r^-1 (sR - zG), where R is the curve point with x == r and the parity
    given by recid. Both parities verify against the same signature, which is
    why the pinning search gets two candidates per sighash.
    """
    x = r
    ysq = (pow(x, 3, P) + 7) % P
    y = pow(ysq, (P + 1) // 4, P)
    if (y * y - ysq) % P != 0:
        return None                      # r is not a valid x-coordinate
    if (y & 1) != (recid & 1):
        y = P - y
    R = (x, y)
    rinv = pow(r, N - 2, N)
    sR = point_mul(s % N, R)
    zG = point_mul(z % N)
    Q = point_mul(rinv, point_add(sR, (zG[0], (-zG[1]) % P)))
    return Q


def varint(v):
    if v < 0xFD:
        return bytes([v])
    if v <= 0xFFFF:
        return b"\xfd" + v.to_bytes(2, "little")
    if v <= 0xFFFFFFFF:
        return b"\xfe" + v.to_bytes(4, "little")
    return b"\xff" + v.to_bytes(8, "little")


def legacy_sighash(version, txid, vout, script_code, outputs, sequence,
                   locktime, hashtype=1):
    """The legacy SIGHASH_ALL preimage for a single-input transaction."""
    pre = (
        version.to_bytes(4, "little")
        + varint(1)
        + txid
        + vout.to_bytes(4, "little")
        + varint(len(script_code))
        + script_code
        + sequence.to_bytes(4, "little")
        + outputs
        + locktime.to_bytes(4, "little")
        + hashtype.to_bytes(4, "little")
    )
    return hashlib.sha256(hashlib.sha256(pre).digest()).digest()


def gen_pinning():
    """Vectors for every step of the QSB pinning inner loop."""
    out = []

    # 1. The legacy sighash, at script lengths that straddle SHA-256 block
    #    boundaries -- which is where the midstate optimisation can go wrong.
    for script_len in [0, 1, 25, 63, 64, 65, 127, 128, 129, 1000, 5000]:
        script_code = bytes(rnd.randrange(256) for _ in range(script_len))
        txid = bytes(rnd.randrange(256) for _ in range(32))
        outputs = varint(1) + (50000).to_bytes(8, "little") + varint(22) + bytes(
            [0x00, 0x14] + [rnd.randrange(256) for _ in range(20)]
        )
        version, vout = 2, rnd.randrange(4)
        for _ in range(2):
            seq = rnd.randrange(2**32)
            lt = rnd.randrange(2**32)
            z = legacy_sighash(version, txid, vout, script_code, outputs, seq, lt)
            out.append(
                f"SIGHASH {version} {txid.hex()} {vout} {script_code.hex()} "
                f"{outputs.hex()} {seq} {lt} {z.hex()}"
            )

    # 2. Public key recovery with a fixed (r, s), both parities.
    for _ in range(24):
        d = rnd.randrange(1, N)
        k = rnd.randrange(1, N)
        R = point_mul(k)
        r = R[0] % N
        msg = rnd.randrange(1, N)
        s = (pow(k, N - 2, N) * (msg + r * d)) % N
        if r == 0 or s == 0:
            continue
        z = rnd.randrange(1, N)
        q0 = recover_pubkey(r, s, z, 0)
        q1 = recover_pubkey(r, s, z, 1)
        if q0 is None or q1 is None:
            continue
        out.append(
            f"RECOVER {r:064x} {s:064x} {z:064x} "
            f"{ser33(q0).hex()} {ser33(q1).hex()}"
        )

    # 3. The puzzle hash: plain RIPEMD-160 of the compressed key. Not HASH160
    #    -- OP_RIPEMD160 is a single hash, and using HASH160 here would search
    #    for a solution to the wrong puzzle.
    for _ in range(16):
        pub = ser33(point_mul(rnd.randrange(1, N)))
        out.append(
            f"PUZZLE {pub.hex()} {hashlib.new('ripemd160', pub).hexdigest()}"
        )

    write("pinning.txt", out,
          "QSB pinning. SIGHASH: version, txid, vout, scriptCode, outputs, "
          "sequence, locktime, sighash. RECOVER: r, s, z, key(recid 0), "
          "key(recid 1). PUZZLE: pubkey, RIPEMD160.")


def main():
    if not os.path.isdir(DATA):
        sys.exit("tools/data is missing; run tools/fetch_data.sh first")
    os.makedirs(OUT, exist_ok=True)
    print("generating vectors...")
    gen_sha512()
    gen_ripemd160()
    gen_encoding()
    gen_bip39()
    gen_bip32()
    gen_address()
    gen_vanity()
    gen_pinning()
    print("done")


if __name__ == "__main__":
    main()
