"""Solve a QSB transaction-pinning puzzle, and write it out for verification.

    ./tools/mojo.sh run examples/qsb_pinning.mojo -- --gpu --level 3
    ./tools/mojo.sh run examples/qsb_pinning.mojo -- --level 2
    ./tools/mojo.sh run examples/qsb_pinning.mojo -- --gpu --level 4 --count 800000000

This is phase one of Quantum-Safe Bitcoin (Levy, 2026): find a transaction
whose derived public key hashes to something Bitcoin will accept as a
signature. The locking script hardcodes a signature, so the key is not chosen
but *determined* by the sighash, and the only way to move the transaction is to
redo the search. The security that buys rests on RIPEMD-160 pre-image
resistance, which Shor's algorithm does not touch.

`--level` selects how much of the DER structure to satisfy. Level 7 is the real
mainnet puzzle at 2^-46.4 — hours on a GPU fleet, and not something to start
here. Lower levels are genuine prefixes of it: the same bytes, checked as far
as the level goes.

  level 1  2^-8      instant
  level 2  2^-16     instant
  level 3  2^-24     seconds on a GPU
  level 4  2^-28.4   a few minutes on a GPU
  level 7  2^-46.4   the mainnet puzzle

The result is written to `qsb_pinning.json` for `examples/node/verify_pinning.js`
to check with bitcoinjs-lib.
"""

from std.pathlib import Path
from std.sys import argv
from std.time import perf_counter_ns

from bitcoin.der import Candidate, PuzzleMode, der_partial, is_valid_der
from bitcoin.pinning import PinningHit, PinningPuzzle, search_cpu
from bitcoin.pinning_gpu import GpuPinning
from bitcoin.sighash import (
    SighashPlan,
    TxTemplate,
    encode_varint,
    put_u64_le,
)
from secp256k1.api import Secp256k1
from secp256k1.util import bytes_to_hex

comptime DEFAULT_SCRIPT_LEN = 5000


def to_candidate(b: List[UInt8]) -> Candidate:
    """The 20-byte puzzle output as a fixed array, for the predicate."""
    var c = Candidate(fill=0)
    for i in range(20):
        c[i] = b[i]
    return c^


def _progress(done: Int, ns: Int):
    var secs = Float64(ns) / 1e9
    var rate = Float64(done) / secs / 1e6
    print(
        "  ...",
        done,
        "candidates in",
        Int(secs),
        "s  (",
        Int(rate * 100) // 100,
        ".",
        Int(rate * 100) % 100,
        "M/s )",
    )


def level_odds(level: Int) -> String:
    if level == 1:
        return "2^-8"
    if level == 2:
        return "2^-16"
    if level == 3:
        return "2^-24"
    if level == 4:
        return "2^-28.4"
    if level == 5:
        return "2^-36.4"
    if level == 6:
        return "2^-44.4"
    return "2^-46.4 (the mainnet puzzle)"


def main() raises:
    var args = argv()
    var use_gpu = False
    var level = 3
    var count = 200000000
    var script_len = DEFAULT_SCRIPT_LEN
    var out_path = String("qsb_pinning.json")

    var i = 1
    while i < len(args):
        var a = String(args[i])
        if a == "--":
            i += 1
        elif a == "--gpu":
            use_gpu = True
            i += 1
        elif a == "--level" and i + 1 < len(args):
            level = Int(String(args[i + 1]))
            i += 2
        elif a == "--count" and i + 1 < len(args):
            count = Int(String(args[i + 1]))
            i += 2
        elif a == "--script-len" and i + 1 < len(args):
            script_len = Int(String(args[i + 1]))
            i += 2
        elif a == "--out" and i + 1 < len(args):
            out_path = String(args[i + 1])
            i += 2
        else:
            raise Error("unrecognized argument: " + a)

    if level < 1 or level > 7:
        raise Error("--level must be between 1 and 7")

    var ctx = Secp256k1()

    # The signature the locking script hardcodes. Its private key is
    # irrelevant to the puzzle -- the script only ever checks that the key the
    # spender supplies verifies against this signature, and that key is fixed
    # by the transaction.
    var sk = List[UInt8](length=32, fill=0)
    sk[31] = 0x2A
    var msg = List[UInt8](length=32, fill=0x11)
    var sig = ctx.sign(msg, sk)[0]
    var puz = PinningPuzzle(ctx, sig)

    # A stand-in for the QSB locking script: the real one carries ~150 dummy
    # signatures and ~150 hash commitments and lands near 10 KB. Only its
    # length matters to the search, since it is the fixed part of the sighash.
    #
    # Filled with OP_1 (0x51) rather than an arbitrary byte on purpose. The
    # legacy sighash strips every OP_CODESEPARATOR (0xab) from the scriptCode
    # before hashing, so a filler of 0xab would make this disagree with
    # bitcoinjs-lib -- which is exactly the sort of thing the independent
    # verification in examples/node is there to catch.
    var script_code = List[UInt8](length=script_len, fill=0x51)
    var outs = List[UInt8]()
    encode_varint(1, outs)
    put_u64_le(48500, outs)
    encode_varint(22, outs)
    outs.append(0x00)
    outs.append(0x14)
    for k in range(20):
        outs.append(UInt8(0x10 + k))
    var txid = List[UInt8](length=32, fill=0)
    for k in range(32):
        txid[k] = UInt8(0xE0 + k) & 0xFF
    var tmpl = TxTemplate(2, txid.copy(), 0, script_code.copy(), outs.copy())
    var plan = SighashPlan(tmpl)

    print("QSB transaction pinning")
    print("=======================")
    print()
    print("hardcoded sig r :", bytes_to_hex(sig.r.to_bytes()))
    print("hardcoded sig s :", bytes_to_hex(sig.s.to_bytes()))
    print(
        "scriptCode      :",
        script_len,
        "bytes ->",
        plan.blocks,
        "SHA-256 blocks precomputed",
    )
    print("puzzle          : level", level, "of 7,", level_odds(level))
    print("searching       :", count, "candidates (each tests two keys)")
    print()

    # Search in visible steps rather than one long silent call: a level-4 or
    # level-5 solve runs for minutes, and a grinder that prints nothing is
    # indistinguishable from a hung one.
    comptime STEP = 20000000
    var hits = List[PinningHit]()
    var done = 0
    var t0 = perf_counter_ns()
    var t1 = t0

    if use_gpu:
        var gpu = GpuPinning(ctx, puz)
        print("device          :", gpu.device_name())
        print()
        while done < count and len(hits) == 0:
            var this = count - done
            if this > STEP:
                this = STEP
            hits = gpu.search(
                ctx,
                puz,
                plan,
                PuzzleMode.DER_PARTIAL,
                level,
                UInt64(done),
                this,
                0,
                1,
            )
            done += gpu.examined
            t1 = perf_counter_ns()
            if len(hits) == 0:
                _progress(done, t1 - t0)
    else:
        print("device          : CPU, one core")
        print()
        while done < count and len(hits) == 0:
            var this = count - done
            if this > STEP:
                this = STEP
            hits = search_cpu(
                ctx,
                puz,
                plan,
                PuzzleMode.DER_PARTIAL,
                level,
                UInt64(done),
                this,
                0,
                1,
            )
            done += this
            t1 = perf_counter_ns()
            if len(hits) == 0:
                _progress(done, t1 - t0)

    var secs = Float64(t1 - t0) / 1e9
    if len(hits) == 0:
        print("no solution in", done, "candidates after", secs, "s")
        print("try a lower --level or a larger --count.")
        return

    var h = hits[0].copy()
    print("SOLVED in", secs, "s")
    print()
    print("  sequence     :", h.sequence)
    print("  locktime     :", h.locktime)
    print("  recid        :", h.recid)
    print("  sighash      :", bytes_to_hex(h.sighash))
    print("  derived key  :", bytes_to_hex(h.pubkey))
    print("  RIPEMD160    :", bytes_to_hex(h.puzzle_sig))
    print()

    # How far up the ladder this candidate actually reached.
    var cand = to_candidate(h.puzzle_sig)
    var reached = 0
    for lv in range(1, 8):
        if der_partial(cand, lv):
            reached = lv
        else:
            break
    print("  DER structure satisfied to level", reached, "of 7")
    print("  full DER valid:", is_valid_der(cand))
    print()

    var j = String("{\n")
    j += (
        '  "note": "QSB transaction pinning, phase 1. Generated by'
        ' mojo-bitcoin.",\n'
    )
    j += '  "level": ' + String(level) + ",\n"
    j += '  "levelReached": ' + String(reached) + ",\n"
    j += (
        '  "fullDerValid": '
        + ("true" if is_valid_der(cand) else "false")
        + ",\n"
    )
    j += '  "tx": {\n'
    j += '    "version": ' + String(2) + ",\n"
    j += '    "txid": "' + bytes_to_hex(txid) + '",\n'
    j += '    "vout": 0,\n'
    j += '    "scriptCode": "' + bytes_to_hex(script_code) + '",\n'
    j += '    "outputs": "' + bytes_to_hex(outs) + '",\n'
    j += '    "sequence": ' + String(h.sequence) + ",\n"
    j += '    "locktime": ' + String(h.locktime) + ",\n"
    j += '    "sighashType": 1\n'
    j += "  },\n"
    j += '  "sigNonce": {\n'
    j += '    "r": "' + bytes_to_hex(sig.r.to_bytes()) + '",\n'
    j += '    "s": "' + bytes_to_hex(sig.s.to_bytes()) + '",\n'
    j += '    "recid": ' + String(h.recid) + "\n"
    j += "  },\n"
    j += '  "expected": {\n'
    j += '    "sighash": "' + bytes_to_hex(h.sighash) + '",\n'
    j += '    "keyNonce": "' + bytes_to_hex(h.pubkey) + '",\n'
    j += '    "puzzleSig": "' + bytes_to_hex(h.puzzle_sig) + '"\n'
    j += "  }\n"
    j += "}\n"
    Path(out_path).write_text(j)
    print("wrote", out_path)
    print("verify it independently with:")
    print(
        "    cd examples/node && npm install && node verify_pinning.js ../../"
        + out_path
    )
