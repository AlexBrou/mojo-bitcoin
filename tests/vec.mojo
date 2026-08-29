"""Loader for the vector files under tests/vectors/.

Same shape as the loader in mojo-secp256k1: whitespace-separated columns, `#`
comments, empty fields preserved. Paths are relative to the repository root, so
tests must be run from there.

Keep vector lines short. Mojo's `String.find` returns a phantom match for a
single-byte needle past 65536 bytes -- it reports the index mod 65536 -- and
`String.split` is built on it, so a line over 64 KiB arrives silently cut into
65535-byte pieces with every later column shifted. The test then fails looking
like a hash bug. `gen_vectors.py` enforces a 60000-byte ceiling;
tools/mojo_memchr_bug_repro.mojo demonstrates it.

One wrinkle this project adds: a BIP-39 mnemonic contains spaces, which would
be read as column separators. `gen_vectors.py` writes them with underscores and
`unmangle` puts the spaces back.
"""

from std.pathlib import Path


@fieldwise_init
struct Row(Copyable, Movable):
    var op: String
    var args: List[String]

    def arg(self, i: Int) raises -> String:
        if i >= len(self.args):
            raise Error("vector row has no column " + String(i))
        return self.args[i]


def load(name: String) raises -> List[Row]:
    var text = Path("tests/vectors/" + name).read_text()
    var rows = List[Row]()
    for line in text.split("\n"):
        var s = String(line).strip()
        if s.byte_length() == 0 or s.startswith("#"):
            continue
        # Keep empty fields: a zero-length hex argument (the empty message in
        # the hash vectors) must not shift the remaining columns.
        var parts = List[String]()
        for p in s.split(" "):
            parts.append(String(p))
        if len(parts) < 2:
            continue
        var args = List[String]()
        for i in range(1, len(parts)):
            args.append(parts[i])
        rows.append(Row(parts[0], args^))
    return rows^


def rows_for(name: String, op: String) raises -> List[Row]:
    """Every row with the given op, raising if there are none.

    A test that silently passes because its vectors are missing is worse than
    no test, so this refuses to return an empty list.
    """
    var out = List[Row]()
    for r in load(name):
        if r.op == op:
            out.append(r.copy())
    if len(out) == 0:
        raise Error("no '" + op + "' vectors in " + name)
    return out^


def unmangle(s: String) -> String:
    """Underscores back to spaces, for mnemonics."""
    var out = String()
    var b = s.as_bytes()
    for i in range(len(b)):
        out += chr(32) if b[i] == 0x5F else chr(Int(b[i]))
    return out^
