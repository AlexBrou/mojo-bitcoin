"""Repro for a Mojo stdlib bug this project has to work around.

`String.find` returns a phantom match — an index where the needle is not — for
any single-byte needle in a string longer than 65536 bytes. `String.split`
inherits it and silently produces extra pieces, which is how it surfaced here:
a test vector line longer than 64 KiB came back as several rows with the
columns shifted, and the test failed looking like a hash bug.

Cause: `_memchr_impl` in std/collections/string/string_span.mojo casts the loop
index into the SIMD mask's type (a UInt16 on a 16-lane target) before adding
the lane offset, truncating the result mod 65536.

Run:  ./tools/mojo.sh run tools/mojo_memchr_bug_repro.mojo
"""

from std.pathlib import Path


def main() raises:
    print("== String.find with a single-byte needle ==")
    for at in materialize[[1000, 65535, 65536, 70000, 2000000]]():
        var buf = List[UInt8](length=at + 40, fill=0x61)  # all "a"
        buf[at] = 0x0A  # one newline, at index `at`
        var s = String(StringSlice(unsafe_from_utf8=buf))
        var got = s.find("\n", 0)
        print(
            "   needle at", at, "-> find returned", got,
            "ok" if got == at else "*** WRONG (index mod 65536) ***",
        )

    print()
    print("== the same bug seen through String.split ==")
    var body = List[UInt8](length=70000, fill=0x61)
    var s2 = String(StringSlice(unsafe_from_utf8=body))
    for i in range(4):
        s2 += "\nshort" + String(i)
    var pieces = 0
    var longest = 0
    for p in s2.split("\n"):
        pieces += 1
        if p.byte_length() > longest:
            longest = p.byte_length()
    print("   one 70000-byte line plus 4 short ones")
    print("   pieces:", pieces, "(want 5)   longest:", longest, "(want 70000)")

    print()
    print("== a two-byte needle takes the other code path and is fine ==")
    var buf3 = List[UInt8](length=2000040, fill=0x61)
    buf3[2000000] = 0x0D
    buf3[2000001] = 0x0A
    var s3 = String(StringSlice(unsafe_from_utf8=buf3))
    print("   find('\\r\\n') ->", s3.find("\r\n", 0), "(want 2000000)")
    print("   find('\\r')   ->", s3.find("\r", 0), "(want 2000000)")
