"""RIPEMD-160, against OpenSSL and the vectors from the original paper.

The round-index and rotation tables in `ripemd160.mojo` are transcribed by
hand; this is what proves the transcription. A single wrong entry changes every
digest, so the paper's short vectors are enough to catch it, and the random
ones cover the padding paths.
"""

from std.testing import assert_equal, TestSuite

from bitcoin.ripemd160 import Ripemd160, ripemd160
from secp256k1.util import bytes_to_hex, hex_to_bytes
from tests.vec import rows_for


def test_ripemd160() raises:
    for r in rows_for("ripemd160.txt", "RMD"):
        assert_equal(bytes_to_hex(ripemd160(hex_to_bytes(r.arg(0)))), r.arg(1))


def test_streaming() raises:
    for r in rows_for("ripemd160.txt", "RMD"):
        var msg = hex_to_bytes(r.arg(0))
        if len(msg) > 200:
            continue
        for cut in range(len(msg) + 1):
            var h = Ripemd160()
            h.write(Span(msg)[0:cut])
            h.write(Span(msg)[cut : len(msg)])
            assert_equal(bytes_to_hex(h.digest()), r.arg(1))


def test_paper_vectors() raises:
    """The five best-known values, spelled out rather than loaded.

    If the vector file were ever regenerated wrongly, these would still fail.
    """
    assert_equal(
        bytes_to_hex(ripemd160("".as_bytes())),
        "9c1185a5c5e9fc54612808977ee8f548b2258d31",
    )
    assert_equal(
        bytes_to_hex(ripemd160("a".as_bytes())),
        "0bdc9d2d256b3ee9daae347be6f4dc835a467ffe",
    )
    assert_equal(
        bytes_to_hex(ripemd160("abc".as_bytes())),
        "8eb208f7e05d987a9b044a8e98c6b087f15a0bfc",
    )
    assert_equal(
        bytes_to_hex(ripemd160("message digest".as_bytes())),
        "5d0689ef49d2fae572b881b123a85ffa21595f36",
    )
    assert_equal(
        bytes_to_hex(ripemd160("abcdefghijklmnopqrstuvwxyz".as_bytes())),
        "f71c27109c692c1b56bbdceb5b9d2865b3708dbc",
    )


def test_one_million_a() raises:
    """The paper's longest vector, built here rather than loaded.

    A megabyte of hex in a vector file cannot survive the loader: Mojo's
    `String.find` mis-reports any single-byte match past 65536 bytes, so
    `String.split` cuts the row into pieces and the columns shift. Building the
    input here sidesteps that, and this is the only vector large enough to
    care.
    """
    var h = Ripemd160()
    var chunk = List[UInt8](length=1000, fill=0x61)  # "a"
    for _ in range(1000):
        h.write(chunk)
    assert_equal(h.hexdigest(), "52783243c1697bdbe16d37f97f68f08325dc1528")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
