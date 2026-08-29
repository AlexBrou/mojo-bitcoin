# Independent verification with bitcoinjs-lib

A QSB pinning solve produced by `examples/qsb_pinning.mojo` is re-checked here
by a completely separate stack: [bitcoinjs-lib][bjs] for the transaction and
the hashes, [@noble/curves][noble] for the elliptic curve work. Nothing here
shares code with the Mojo implementation, which is the point.

[bjs]: https://github.com/bitcoinjs/bitcoinjs-lib
[noble]: https://github.com/paulmillr/noble-curves

```bash
npm install

# from the repository root first:
#   ./tools/mojo.sh run examples/qsb_pinning.mojo -- --gpu --level 3
node verify_pinning.js ../../qsb_pinning.json
```

The five checks mirror what the locking script does:

| # | check | who does it on chain |
|---|---|---|
| 1 | the transaction hashes to the claimed sighash | the interpreter |
| 2 | the derived key is what ECDSA recovery gives | implied by 3 |
| 3 | the hardcoded signature verifies against that key | `OP_CHECKSIGVERIFY` |
| 4 | RIPEMD-160 of the key is the claimed 20 bytes | `OP_RIPEMD160` |
| 5 | those 20 bytes parse as a DER signature | `OP_CHECKSIGVERIFY` |

Step 5 reports how far up the difficulty ladder the solve reached. Level 7 is
the real 2^-46.4 mainnet puzzle; the lower levels are genuine prefixes of it.

The DER check here is written from Bitcoin's **consensus** rules rather than
borrowed from bitcoinjs's own decoder, which also enforces policy — low-S and a
strict sighash byte. When a solve does reach level 7 the script reports what the
strict decoder makes of it too, since that difference is exactly why a QSB
transaction needs miner-direct submission rather than the public mempool.
