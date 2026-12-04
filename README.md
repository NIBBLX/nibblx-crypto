# NIBBLX Cryptographic Suite (`nibblx512` + `nibblx-pq`)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24688864.svg)](https://doi.org/10.5281/zenodo.24688864)

**Zero-Dependency, `#![no_std]` Post-Quantum Cryptography & High-Speed Sponge AEAD in Pure Rust.**

Architected by **Akash Patra (NIBBLX)** — ORCID: [`0009-0002-6774-7734`](https://orcid.org/0009-0002-6774-7734)

Built for bare-metal operating systems, embedded hardware (`x86_64` & `aarch64`), secure multi-camera surveillance, and sovereign network tunnels.

---

## Workspace Architecture

| Crate | Version | Role & Primitives | Safety & Environment |
| :--- | :--- | :--- | :--- |
| **`nibblx-pq`** | `v0.1.0` | **ML-KEM-1024** (FIPS 203 Category 5, §7.2/§7.3 checks), **`mmCipher`** multi-recipient batching (duplicate-key rejection & $H_{c_2}$ commitment), 1-RTT / 2-RTT authenticated handshake (Ephemeral Mode A & 256-bit PSK Mode B), 2-step `RecordNonceCounter` with 128-bit RFC 6479 sliding anti-replay window | `#![no_std]`, `#![deny(unsafe_code)]` (single scoped `write_volatile` in `zeroize_poly`), 0 external dependencies |
| **`nibblx512`** | `v4.0.1` | 512-bit bijective **ARX-Chi Sponge** ($P_{16} / P_{20} / P_{32}$), **SIV** nonce-misuse-resistant AEAD (`EnterpriseSiv256` / `HighSecSiv256` / `SovereignMax256`), 64 KB streaming chunk engine with checked `RootFinalizer` bounds, C11 FFI, `.mrf4` encrypted vault format | `#![no_std]`, 0 external dependencies, RAII volatile memory zeroization |

---

## Cryptographic Security Bounds

| Security Component | Classical Bound | Quantum Bound | Standard / Notes |
| :--- | :--- | :--- | :--- |
| **ML-KEM-1024 (Module-LWE)** | $2^{256}$ | $2^{232}$ (Core-SVP) | NIST Category 5 ($k=4, n=256, q=3329$) |
| **NIBBLX-512 AEAD (256-bit Key)** | $2^{256}$ | $2^{128}$ (Grover Q1) | Nonce-misuse resistant 2-pass SIV construction |
| **Transcript Hash ($H_{\text{tr}}$)** | $2^{128}$ (Birthday) | $2^{85.3}$ (BHT) / $2^{128}$ (CNS) | 256-bit sponge output & capacity |
| **Decryption Failure Rate (DFR)** | $\le 2^{-174.8}$ | $\le 2^{-174.8}$ | $\le 2^{-168.80}$ at $M=64$; $\le 2^{-164.80}$ at $M=1024$ |
| **Multi-Recipient Amortization** | Up to **8.62x** less data | — | Shared $\rho_{\text{grp}}$ + $`H_{\text{c2\_all}}`$ group commitment |

---

## Verification & Side-Channel Audit (`v4.0.1-pq` / `r10` — 13/13 Gates)

### `nibblx-pq` Verification (`nibblx-pq/verify_pq.sh` — 5/5 PASS)
1. **[1/5] Strict Linting & `#![no_std]`:** `cargo clippy --all-targets --all-features --release -- -D warnings` — **PASS** (0 warnings).
2. **[2/5] FIPS 203 KATs & Adversarial Regression Suite:** Exhaustive NTT/Barrett/Montgomery bounds, FIPS 203 §7.2/§7.3 checks, implicit rejection, post-squeeze `KeccakSponge::absorb` panic guard, 1-RTT/2-RTT policy locks, 128-bit RFC 6479 sliding window, and `mmCipher` partitioning & duplicate-key rejection — **PASS** (6/6 tests, `0.00s`).
3. **[3/5] Miri Strict-Provenance Audit:** `MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test --all-features` — **PASS** (6/6 tests, 0 Undefined Behavior, 0 integer overflows).
4. **[4/5] `llvm-objdump` Machine-Code Audit (`x86_64` & `aarch64`):** **PASS** — **0 hardware divisions** across all 58 functions (`19,723` insns on `x86_64`; `19,169` insns on `aarch64`) and **0 secret-dependent branches/calls** in all 6 leaf reduction/compression/selection kernels.
5. **[5/5] `dudect` Constant-Time Timing Audit (`ML-KEM-1024::decaps`):** **1,000,000-sample** Welch's $t$-test comparing valid vs. tampered implicit-rejection ciphertexts — **PASS** (`Max |t| = 2.3346`, threshold `< 4.5`).

### `nibblx512` Verification (`nibblx512/verify_all.sh` — 8/8 PASS)
- **Clippy & `#![no_std]`:** 0 warnings.
- **Release & Miri Tests:** **9/9** release tests (`0.02s`) and **9/9** Miri `-Zmiri-strict-provenance` tests (`32.62s`, 0 UB), including `RootFinalizer` `MAX_CHUNKS - 1` / `total_bytes` overflow boundary and bit-exact 3-profile KATs.
- **C11 FFI & Disassembly:** ASan/UBSan/Alignment hostile-caller suite PASS; **12/12** `llvm-objdump` symbols (`x86_64` Scalar+AVX2 and `aarch64` Scalar+NEON for $P_{16}/P_{20}/P_{32}$) with **0 branches, 0 calls, 0 divisions**.
- **Side-Channel, Throughput & Statistical:** 3-suite `dudect` PASS (`Max |t|`: `1.1482`, `2.8462`, `1.2475` < `4.5`); AVX2 `EnterpriseSiv256` `161.5 MB/s` (1-core) / `613.2 MB/s` (8-core); `.mrf4` CLI downgrade lock PASS; 1 GB PractRand `0` failures.

---

## Quick Verification

~~~bash
(cd nibblx512 && bash verify_all.sh) && (cd nibblx-pq && bash verify_pq.sh)
~~~

## Citation & License

Cite via GitHub's **"Cite this repository"** button (`CITATION.cff`). Dual-licensed under **MIT** or **Apache-2.0** at your option.
