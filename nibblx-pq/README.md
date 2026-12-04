# `nibblx-pq` v0.1.0 — Post-Quantum Network & Key-Exchange Layer for NIBBLX-512 v4.0.1

Zero-dependency, `#![no_std]`, `#![deny(unsafe_code)]` sibling crate providing NIST FIPS 203 ML-KEM-1024, `mmCipher`-style multi-recipient broadcast batching, and a 1-RTT / 2-RTT Mode A (ephemeral) & Mode B (256-bit PSK) handshake bound to `nibblx512 v4.0.1`.

## Safety & `unsafe_code` Policy
- Crate-wide `#![deny(unsafe_code)]` across all cryptographic, NTT, batch, and handshake modules.
- Single scoped `unsafe` block strictly for `core::ptr::write_volatile` in `mlkem1024::zeroize_poly` (plus `#[no_mangle]` inside `#[cfg(feature = "audit")]` `src/audit_symbols.rs` for disassembly auditing).

## Architecture
- **`src/sha3.rs`:** Pure `#![no_std]` 0-branch Keccak-f[1600] (`SHA3-256`, `SHA3-512`, `SHAKE128`, `SHAKE256`).
- **`src/ntt.rs`:** 0-branch, 0-division Montgomery (`QINV = -3327`) & Barrett (`v = 20159` in `i32`) NTT over $R_{3329}$, exact `Compress_d` (`M = 20_642_679`, `>> 36`), `Decompress_d`, and 4x-unrolled `ct_select_32`.
- **`src/mlkem1024.rs`:** Full NIST FIPS 203 ML-KEM-1024 with encapsulation-key modulus checks (`< 3329`), §7.3 `DecapsulationKey::from_bytes` consistency check, constant-time $\text{FO}^\perp$ implicit rejection, and volatile/fenced RAII zeroization.
- **`src/batch.rs`:** Shared-$\rho_{\text{grp}}$ multi-recipient batching (`1,408 + 160 * M` B, `MAX_BATCH_RECIPIENTS = 65_536`), `dk.ek == recipients[idx]` verification, and full-vector `H_c2_all = SHA3-256(c2_0 || ... || c2_{M-1})` binding in both valid and implicit-rejection branches.
- **`src/handshake.rs`:** Mode A (`DOM_PQ_EXTRACT = 0x51`) and Mode B 256-bit PSK (`DOM_PQ_EXTRACT_PSK = 0x59`) handshake with strict pre-KEM `require_psk` policy lock, `ServerPendingState::into_keys_1rtt()` (rejecting when 2-RTT is negotiated), and 2-step `RecordNonceCounter` (`peek_nonce` + post-AEAD `commit_recv_seq`) with a 128-bit RFC 6479 sliding anti-replay window.

## Verified 5-Gate Audit Results (`verify_pq.sh`)
1. **Gate 1 (Clippy `-D warnings` + `#![no_std]`):** 0 warnings, 0 errors.
2. **Gate 2 (Release Unit, FIPS 203 KAT, Batch & Handshake Regression Tests):** 5/5 PASS (`0.00s`).
3. **Gate 3 (Miri `-Zmiri-strict-provenance`):** 5/5 PASS, 0 UB.
4. **Gate 4 (`llvm-objdump` Disassembly Audit — `x86_64` & `aarch64`):**
   - 6/6 leaf primitives (`montgomery_reduce`, `barrett_reduce`, `compress_{11,5,1}`, `ct_select_32`): 0 branches, 0 calls, 0 hardware divisions.
   - Whole-crate zero-division scan: **0 hardware divisions across all 57 functions** (`18,485` insns on `x86_64`, `16,534` insns on `aarch64`).
5. **Gate 5 (`dudect_pq` Constant-Time Timing Audit on `ML-KEM-1024.Decaps`):**
   - **1,000,000 samples** (valid vs. 1-bit tampered implicit rejection): **`Max |t| = 1.9070`** (threshold `< 4.5`) -> PASS.

## Quick Start
```bash
bash verify_pq.sh
```

## License
Dual-licensed under `MIT OR Apache-2.0`.
