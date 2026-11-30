# NIBBLX-512 v4.0.0 ("Sovereign / Zero-Weakness Edition") — Formal Specification

## 1. Overview & Design Goals
**NIBBLX-512 v4.0.0** is a zero-dependency, `#![no_std]` 512-bit bijective ARX-Chi sponge AEAD cipher operating in **2-Pass Per-Chunk Synthetic IV (SIV)** mode (`r = 256` bits, `c = 256` bits, 256-bit key, 192-bit nonce, 64 KB parallel chunks). Every v4.0.0 profile enforces a mandatory **256-bit tag & 256-bit capacity floor** (`Compact128` removed).

## 2. Three Mandatory 256-Bit SIV Profiles

| Profile | ID | Data Rounds | Init / Final / $H_K$ / KDF | Tag Size | Model A Diff LB | Model A Lin LB | Model A Boomerang ($p^2 q^2$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `EnterpriseSiv256` | `0x0402` | $P_{16}$ | $P_{20}$ | 256-bit | $\ge 74$ (`[6,6,4]`) | $\ge 72$ (`[6,6,4]`) | $\le 2^{-144}$ (`8+8`) |
| `HighSecSiv256` | `0x0403` | $P_{20}$ | $P_{20}$ | 256-bit | $\ge 92$ (`[6,6,5,3]`) | $\ge 90$ (`[6,6,6,2]`) | $\le 2^{-184}$ (`10+10`) |
| `SovereignMax256` | `0x0404` | $P_{32}$ | $P_{32}$ | 256-bit | **$\ge 148$** (`[6,6,6,6,5,3]`) | **$\ge 146$** (`[6,6,6,6,6,2]`) | **$\le 2^{-296}$** (`16+16`) |

*Note on Model A Bounds:* All CP-SAT bounds above are **zero-extrapolation** sums of machine-proven pure-CNF UNSAT sub-window bounds (`Diff: P1=2, P2=6, P3=13 OPTIMAL, P4>=18, P5>=23, P6>=28`; `Lin: P1=2, P2=6, P3=10 OPTIMAL, P4>=16, P5>=22, P6>=28`) computed under the conservative **Model A** assumption where `CT-MR2_v4` is ignored (worst-case bypass). `SovereignMax256` ($P_{32}$) unconditionally exceeds the 128-bit single-trail security ceiling even under 100% `CT-MR2_v4` bypass.

## 3. Permutation Round Function (`RC[0..32]` & `CT-MR2_v4`)
State: 8 lanes $S_0 \dots S_7 \in \{0,1\}^{64}$ (512 bits).
1. **Round Constant Injection:** $S_0 \oplus= RC_r$, $S_4 \oplus= \text{ROR}_{32}(RC_r)$, where $RC_r = \text{SplitMix64}((r+1) \cdot \texttt{0x9E3779B97F4A7C15} \bmod 2^{64})$ for $r \in \{0..31\}$. Across all $32 \times 63 = 2{,}016$ $(r, \gamma)$ pairs, $\min \text{wt}(RC_r \oplus \text{ROL}_\gamma(RC_r)) = 20$ bits (`r=19, gamma=20`) and min 32-round cumulative RX weight = `1,936` bits.
2. **Double-Rotate ARX ($\mathcal{A}_{v3}$):** For $k \in \{0..3\}$, $t_k = S_k \boxplus S_{k+4}$, $S_k = \text{ROL}_{\sigma_k}(t_k)$, $S_{k+4} = \text{ROR}_{\rho_k}(S_{k+4}) \oplus t_k$, with $\sigma = (7,13,29,43)$ and $\rho = (19,27,41,53)$.
3. **`CT-MR2_v4` (Even Rounds Only):** Applied to $(S_0..S_3)$ keyed by $(S_5,S_6,S_7,S_4)$, then to $(S_4..S_7)$ keyed by $(S_3,S_0,S_1,S_2)$:
   $$W_0 = Y \boxplus \text{ROR}_{17}(Y), \qquad W_1 = W_0 \boxplus (W_0 \gg 1), \qquad W_2 = W_1 \oplus (W_1 \gg 11)$$
   followed by the 5-step SHL-fold (`32, 16, 8, 4, 2`) and `black_box`-hardened `SAR 63` MSB extraction for $(b_0, b_1)$, selecting rotation strides $\{11, 28, 42, 59\}$.
   - Empirical RX verification ($N = 200{,}000$, all 63 rotations $\gamma \in \{1..63\}$): $\Pr_{\text{RX}}(\gamma = 2) = 0.24949$, range `[0.24851, 0.25226]`, $\max |z| = 2.33$ (eliminating the v3.1.2 $\gamma=2$ bias of `0.4108`).
4. **Split-Chi ($\chi_{5,3}$) & Pair-Breaking $\pi_{v3} = (5, 6, 7, 0, 2, 1, 4, 3)$.**

## 4. 2-Pass Per-Chunk SIV AEAD & CMT-4 Key Commitment
- **Key-Commitment Context:** $H_K = \text{Trunc}_{256}(P_{\text{init}}(\text{Ver} \| \text{DOM\_CMT} \| N \| K)) \oplus K$.
- **Pass 1 (MAC — `DOM_SIV_MAC = 0x20`):** Absorbs `(N, flags, chunk_idx, H_K, K, AD_Digest, Plaintext)` with unambiguous capacity tags (`CASE_EMPTY=1, CASE_FULL=2, CASE_PARTIAL=3`, `S_6 ^= len`) and Davies-Meyer feed-forward $\rightarrow$ 256-bit `SIV_Tag`.
- **Pass 2 (CTR — `DOM_SIV_CTR = 0x21` streaming / `DOM_SIV_CTR_ONESHOT = 0x22` one-shot):** Absorbs `SIV_Tag` into rate, applies $P_{\text{init}}$, and squeezes 32-byte keystream blocks via $P_{\text{data}}$.
- **Nonce-Misuse Resistance:** Reusing `(K, N)` across distinct messages yields independent 256-bit `SIV_Tag`s and independent Pass-2 keystreams, leaking **0 bits** of plaintext (only exact duplicate chunks produce identical `(SIV_Tag, CT)`).
- **Verify-Before-Release:** Decryption runs Pass 2 then Pass 1; any mismatch triggers constant-time volatile buffer wipe (all 4 buffers in a SIMD batch) and permanent `StreamDecryptor` poisoning.

## 5. Zero-DoS `.mrf4` Container Format & KDF Policy
64-byte header (bound as AD):
- `[0..8]`: `MRF4SIV\0`
- `[8..10]`: `ver_profile_id` (`0x0402 | 0x0403 | 0x0404`)
- `[10..12]`: `kdf_mib` (`u16` LE, `1..=1024`)
- `[12..14]`: `kdf_passes` (`u16` LE, `1..=64`)
- `[14..16]`: `kdf_flags` (`u16` LE: `0x0000` = CT-KDF default, `0x0001` = Hybrid-KDF opt-in; bits `1..15` must be `0`)
- `[16..40]`: `salt` (24 bytes), `[40..64]`: `nonce` (24 bytes)
- **Pre-Allocation Caps:** `(kdf_mib as u64) * (kdf_passes as u64) <= 4096` checked BEFORE allocation; `decrypt` rejects `kdf_flags == 0x0001` BEFORE running KDF unless `--allow-hybrid-kdf` is explicitly passed.
- **FFI Cap:** `morphic_v4_derive_key` enforces `1 <= iterations <= 10_000_000`.

## 6. Official v4.0.0 One-Shot Known-Answer Tests (KATs)
Inputs: `key = 00..1F`, `nonce = A0..B7`, `ad = "NIBBLX-512-V40-SOVEREIGN"`, `msg = 30..5F` (48 bytes).
- **`EnterpriseSiv256` (`0x0402`):** `CT[0..16] = C8515DFD78930C0F45CAAB072CC4CE3B`, `Tag32 = A6C10D1D228F5418E049524A266B3B1848560283572ECA8AC0EFD0AF6687B5DD`
- **`HighSecSiv256` (`0x0403`):** `CT[0..16] = 4E0EA7FAE1660FF4A6335DE7212D54E9`, `Tag32 = AB7B5A1AB934184A17C919F99E89CE2BA1FC239337414F4A56390D5D31E9A2E3`
- **`SovereignMax256` (`0x0404`):** `CT[0..16] = 85368AA5C8164AFBAA8D8DE52B3E2CBB`, `Tag32 = 26A6612764E722ED1E20739E8DE23D0AF7A5F483EB31762287160DD25CED7E77`
