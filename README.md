# NIBBLX Cryptographic Suite (`nibblx512` + `nibblx-pq`)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24688864.svg)](https://doi.org/10.5281/zenodo.24688864)

**Zero-Dependency, `#![no_std]` Post-Quantum Cryptography & High-Speed Sponge AEAD in Pure Rust.**

Architected by **Akash Patra (NIBBLX)** — ORCID: [`0009-0002-6774-7734`](https://orcid.org/0009-0002-6774-7734)

Built for bare-metal operating systems, embedded hardware (`x86_64` & `aarch64`), secure multi-camera surveillance, and sovereign network tunnels.

---

## Workspace Architecture

| Crate | Version | Role & Primitives | Safety & Environment |
| :--- | :--- | :--- | :--- |
| **`nibblx-pq`** | `v0.1.0` | **ML-KEM-1024** (FIPS 203 Category 5), **`mmCipher`** multi-recipient batching, 1-RTT / 2-RTT authenticated handshake (Ephemeral Mode A & 256-bit PSK Mode B), stateful non-wrapping `RecordNonceCounter` | `#![no_std]`, `#![forbid(unsafe_code)]`, 0 external dependencies |
| **`nibblx512`** | `v4.0.1-r3` | 512-bit bijective **ARX-Chi Sponge** ($P_{16} / P_{20} / P_{32}$), **SIV** nonce-misuse-resistant AEAD (`EnterpriseSiv256` / `SovereignMax256`), 64 KB streaming chunk engine, `.mrf4` encrypted vault format | `#![no_std]`, 0 external dependencies, RAII memory zeroization |

---

## Cryptographic Security Bounds

| Security Component | Classical Bound | Quantum Bound | Standard / Notes |
| :--- | :--- | :--- | :--- |
| **ML-KEM-1024 (Module-LWE)** | $2^{256}$ | $2^{232}$ (Core-SVP) | NIST Category 5 ($k=4, n=256, q=3329$) |
| **NIBBLX-512 AEAD (256-bit Key)** | $2^{256}$ | $2^{128}$ (Grover Q1) | Nonce-misuse resistant SIV construction |
| **Transcript Hash ($H_{\text{tr}}$)** | $2^{128}$ (Birthday) | $2^{85.3}$ (BHT) / $2^{128}$ (CNS) | 256-bit sponge output & capacity |
| **Decryption Failure Rate (DFR)** | $\le 2^{-174.8}$ | $\le 2^{-174.8}$ | $\le 2^{-168.80}$ at $M=64$; $\le 2^{-164.80}$ at $M=1024$ |
| **Multi-Recipient Amortization** | Up to **8.62x** less data | — | Shared $\rho_{\text{grp}}$ + $`H_{\text{c2\_all}}`$ group commitment |

---

## Verification & Side-Channel Audit (`r5` Release)

Every release candidate passes all 5 automated verification gates (`nibblx-pq/verify_pq.sh`):

1. **[1/5] Strict Linting & `#![no_std]`:** `cargo clippy --all-targets --all-features -- -D warnings` — **PASS** (0 warnings).
2. **[2/5] FIPS 203 KATs & Adversarial Regression Suite:** Exhaustive NTT/Barrett/Montgomery domain bounds, implicit rejection, 1-RTT/2-RTT downgrade locks, `RecordNonceCounter` ceiling, and `mmCipher` group partitioning tests — **PASS** (5/5 tests).
3. **[3/5] Miri Strict-Provenance Audit:** `cargo +nightly miri test` — **PASS** (0 Undefined Behavior, 0 integer overflows).
4. **[4/5] `llvm-objdump` Machine-Code Audit (`x86_64` & `aarch64`):** **PASS** — **0 hardware divisions** across all 57 functions (`17,918` insns on `x86_64`; `16,739` insns on `aarch64`) and **0 secret-dependent branches** in leaf reduction/compression/selection kernels.
5. **[5/5] `dudect` Constant-Time Timing Audit (`ML-KEM-1024::decaps`):** 10,000-sample Welch's $t$-test comparing valid vs. tampered implicit-rejection ciphertexts — **PASS** (`Max |t| = 1.3969`, threshold `< 4.5`).

---

## Quick Verification

~~~bash
cd nibblx-pq
bash verify_pq.sh
~~~

## Citation & License

Cite via GitHub's **"Cite this repository"** button (`CITATION.cff`). Dual-licensed under **MIT** or **Apache-2.0** at your option.
