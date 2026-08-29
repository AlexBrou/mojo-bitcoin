#!/usr/bin/env node
"use strict";
/**
 * Independently verify a QSB transaction-pinning solve produced by
 * mojo-bitcoin, using bitcoinjs-lib and @noble/curves.
 *
 *     node verify_pinning.js ../../qsb_pinning.json
 *
 * Nothing here shares code with the Mojo implementation. bitcoinjs-lib
 * recomputes the legacy sighash and the RIPEMD-160; @noble/curves does the
 * public key recovery and the ECDSA verification that OP_CHECKSIGVERIFY would
 * do. If all of it agrees, the solve is real.
 *
 * The five checks mirror what the locking script does:
 *
 *   1. the transaction hashes to the sighash the search claimed;
 *   2. the derived key is what ECDSA recovery gives for that sighash;
 *   3. the hardcoded signature verifies against that key   <- OP_CHECKSIGVERIFY
 *   4. RIPEMD-160 of the key is the 20 bytes claimed;      <- OP_RIPEMD160
 *   5. those 20 bytes parse as a DER signature.            <- OP_CHECKSIGVERIFY
 */

const fs = require("fs");
const path = require("path");
const bitcoin = require("bitcoinjs-lib");
const { secp256k1 } = require("@noble/curves/secp256k1");

const file = process.argv[2] || path.join(__dirname, "..", "..", "qsb_pinning.json");
const sol = JSON.parse(fs.readFileSync(file, "utf8"));

let failures = 0;
function check(label, got, want) {
  const ok = got === want;
  if (!ok) failures++;
  console.log(`  ${ok ? "PASS" : "FAIL"}  ${label}`);
  if (!ok) {
    console.log(`        got  ${got}`);
    console.log(`        want ${want}`);
  }
  return ok;
}
function assert(label, cond) {
  if (!cond) failures++;
  console.log(`  ${cond ? "PASS" : "FAIL"}  ${label}`);
  return cond;
}

/**
 * Consensus-level DER structure test on a 20-byte string, and how far up the
 * ladder it reaches. Deliberately written from the Bitcoin rules rather than
 * borrowed from bitcoinjs, whose decoder also enforces policy (low-S, strict
 * sighash byte) that consensus does not.
 */
function derLevel(b) {
  const INT_TOTAL = b.length - 7; // 13 for a 20-byte candidate
  if (b[0] !== 0x30) return 0;
  if (b[1] !== b.length - 3) return 1;
  if (b[2] !== 0x02) return 2;
  const rlen = b[3];
  if (rlen < 1 || rlen > INT_TOTAL - 1) return 3;
  if (b[4 + rlen] !== 0x02) return 4;
  if (b[5 + rlen] !== INT_TOTAL - rlen) return 5;
  const intOk = (off, len) => {
    if (len === 0) return false;
    if (b[off] & 0x80) return false;
    if (len > 1 && b[off] === 0 && !(b[off + 1] & 0x80)) return false;
    return true;
  };
  if (!intOk(4, rlen) || !intOk(6 + rlen, INT_TOTAL - rlen)) return 6;
  return 7;
}

console.log("QSB pinning solve — independent verification");
console.log("===========================================");
console.log();
console.log(`file        : ${file}`);
console.log(`bitcoinjs   : ${require("bitcoinjs-lib/src/index.js") ? "6.x" : "?"}`);
console.log(`claimed     : level ${sol.levelReached} of 7 (searched for level ${sol.level})`);
console.log();

// ---------------------------------------------------------------- 1. sighash
//
// Rebuild the transaction and let bitcoinjs compute the legacy SIGHASH_ALL.
const tx = new bitcoin.Transaction();
tx.version = sol.tx.version;
tx.locktime = sol.tx.locktime;
tx.addInput(
  Buffer.from(sol.tx.txid, "hex"), // internal byte order, as serialized
  sol.tx.vout,
  sol.tx.sequence
);

// The outputs blob is the varint count followed by the serialized outputs.
const outs = Buffer.from(sol.tx.outputs, "hex");
let p = 0;
const nOut = outs[p++]; // the example never exceeds 252 outputs
for (let i = 0; i < nOut; i++) {
  const value = Number(outs.readBigUInt64LE(p));
  p += 8;
  const len = outs[p++];
  tx.addOutput(outs.subarray(p, p + len), value);
  p += len;
}

const scriptCode = Buffer.from(sol.tx.scriptCode, "hex");
const sighash = tx.hashForSignature(0, scriptCode, sol.tx.sighashType);

console.log("1. the transaction hashes to the claimed sighash");
check("bitcoinjs hashForSignature", sighash.toString("hex"), sol.expected.sighash);
console.log();

// ------------------------------------------------------- 2. key recovery
//
// The locking script hardcodes (r, s). Because they are fixed, the public key
// that satisfies OP_CHECKSIG is determined by the sighash — nobody chooses it.
const r = BigInt("0x" + sol.sigNonce.r);
const s = BigInt("0x" + sol.sigNonce.s);
const sig = new secp256k1.Signature(r, s).addRecoveryBit(sol.sigNonce.recid);
const recovered = sig.recoverPublicKey(sighash);
const keyNonce = Buffer.from(recovered.toRawBytes(true)).toString("hex");

console.log("2. the derived key is what ECDSA recovery gives");
check("@noble/curves recoverPublicKey", keyNonce, sol.expected.keyNonce);
console.log();

// ------------------------------------------------- 3. OP_CHECKSIGVERIFY
console.log("3. the hardcoded signature verifies against that key");
assert(
  "secp256k1.verify(sigNonce, sighash, keyNonce)",
  secp256k1.verify(sig, sighash, Buffer.from(keyNonce, "hex"))
);
console.log();

// ------------------------------------------------------ 4. OP_RIPEMD160
const puzzle = bitcoin.crypto.ripemd160(Buffer.from(keyNonce, "hex"));
console.log("4. RIPEMD-160 of that key is the claimed puzzle output");
check("bitcoinjs crypto.ripemd160", puzzle.toString("hex"), sol.expected.puzzleSig);
console.log();

// ------------------------------------------- 5. the hash-to-signature puzzle
const level = derLevel(puzzle);
console.log("5. those 20 bytes read as a DER signature");
console.log(`     ${puzzle.toString("hex")}`);
const names = [
  "nothing",
  "0x30 SEQUENCE tag",
  "+ length byte 17",
  "+ 0x02 INTEGER tag for r",
  "+ r length in range",
  "+ 0x02 INTEGER tag for s",
  "+ s length consistent",
  "+ r and s positive and minimal  == FULL DER",
];
for (let i = 1; i <= 7; i++) {
  console.log(`     ${i <= level ? "[x]" : "[ ]"} level ${i}: ${names[i]}`);
}
assert(`reaches the claimed level ${sol.levelReached}`, level === sol.levelReached);
assert("agrees with the Mojo full-DER verdict", (level === 7) === sol.fullDerValid);
console.log();

if (level === 7) {
  console.log("   This is a complete hash-to-signature solve: the script's");
  console.log("   second OP_CHECKSIGVERIFY would accept these bytes.");
  let policy;
  try {
    bitcoin.script.signature.decode(puzzle);
    policy = "accepted";
  } catch (e) {
    policy = `rejected (${e.message})`;
  }
  console.log(`   bitcoinjs strict (policy-level) decoder: ${policy}`);
  console.log("   Consensus is what a miner enforces; strict encoding is");
  console.log("   relay policy, which is why QSB needs miner-direct submission.");
} else {
  const bitsDone = [0, 8, 16, 24, 28.4, 36.4, 44.4, 46.4][level];
  console.log(`   Partial solve: 2^-${bitsDone} of the 2^-46.4 mainnet puzzle.`);
  console.log(`   The bytes checked are the same ones a full solve pins down;`);
  console.log(`   the rest needs ${(2 ** (46.4 - bitsDone)).toExponential(2)}x more work.`);
}

console.log();
console.log(failures === 0
  ? "ALL CHECKS PASSED — bitcoinjs-lib and @noble/curves agree with mojo-bitcoin."
  : `${failures} CHECK(S) FAILED`);
process.exit(failures === 0 ? 0 : 1);
