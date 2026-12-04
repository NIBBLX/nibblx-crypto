//! `mmCipher`-Style Shared-$\rho_{\text{grp}}$ Multi-Recipient Broadcast ML-KEM-1024 (`#![no_std]`).
//!
//! Amortizes the `1,408`-byte $c_1 = \text{Compress}_{11}(\mathbf{A}^T \mathbf{r} + \mathbf{e}_1)$
//! component across $M$ recipients sharing common matrix seed $\rho_{\text{grp}}$, reducing total
//! ciphertext bandwidth to `1,408 + 160 * M` bytes while preserving outsider IND-CCA2 via
//! multi-recipient $\text{FO}^\perp$ with constant-time implicit rejection.
//!
//! Security Note: All $M$ recipients in a batch recover the same group broadcast key $K_{\text{grp}}$.
//! Do NOT use shared-$\mathbf{u}$ batching across mutually untrusted independent sessions requiring
//! pairwise key isolation (use single-recipient `mlkem1024` for independent sessions).

use nibblx512::ct_ops;

use crate::constants::DOM_PQ_BATCH_GRP;
use crate::mlkem1024::{
    decode_msg_poly, decode_poly12, encode_poly11_compressed, encode_poly5_compressed,
    kpke_decrypt_raw, kpke_keygen_from_seeds, ntt_dot_inv, prf_cbd2, sample_cbd2, sample_ntt,
    validate_t_hat_bytes, zeroize_poly, zeroize_polyvec, SharedSecret, K, N,
};
use crate::ntt::{ct_select_32, ntt as fwd_ntt, poly_add_assign};
use crate::sha3::{sha3_256, sha3_512, shake256_into, KeccakSponge};
use crate::PqError;

pub const BATCH_EK_LEN: usize = 384 * K; // 1,536 bytes (matrix seed rho_grp is shared)
pub const BATCH_C1_LEN: usize = 352 * K; // 1,408 bytes (sent ONCE for all M recipients)
pub const BATCH_C2_LEN: usize = 160; // 160 bytes per recipient
/// Hard upper bound on recipients per batch (prevents `8 + recipient_idx` wraparound and DoS).
pub const MAX_BATCH_RECIPIENTS: usize = 65_536;

/// Per-recipient public key (`1,536 B`) under a shared group matrix seed $\rho_{\text{grp}}$.
#[derive(Clone, PartialEq, Eq)]
pub struct BatchEncapsKey {
    bytes: [u8; BATCH_EK_LEN],
}

impl BatchEncapsKey {
    pub fn from_bytes(bytes: [u8; BATCH_EK_LEN]) -> Result<Self, PqError> {
        validate_t_hat_bytes(&bytes)?;
        Ok(Self { bytes })
    }

    pub fn as_bytes(&self) -> &[u8; BATCH_EK_LEN] {
        &self.bytes
    }
}

/// Per-recipient secret key under a shared $\rho_{\text{grp}}$ with RAII zeroization on Drop.
pub struct BatchDecapsKey {
    dk_pke: [u8; 384 * K],
    ek: [u8; BATCH_EK_LEN],
    rho_grp: [u8; 32],
    z: [u8; 32],
}

impl Drop for BatchDecapsKey {
    fn drop(&mut self) {
        ct_ops::secure_zeroize_bytes(&mut self.dk_pke);
        ct_ops::secure_zeroize_bytes(&mut self.z);
    }
}

/// Computes the 256-bit recipient-set digest $H_{\text{grp}}$ binding $\rho_{\text{grp}}$, $M$,
/// and every recipient's public key in order.
pub fn compute_group_digest(rho_grp: &[u8; 32], recipients: &[BatchEncapsKey]) -> [u8; 32] {
    let mut sp = KeccakSponge::<136, 0x06>::new();
    sp.absorb(&[DOM_PQ_BATCH_GRP as u8]);
    sp.absorb(rho_grp);
    sp.absorb(&(recipients.len() as u32).to_le_bytes());
    for ek in recipients {
        sp.absorb(ek.as_bytes());
    }
    let mut out = [0u8; 32];
    sp.squeeze(&mut out);
    out
}

/// Generates a recipient keypair under the shared group matrix seed $\rho_{\text{grp}}$.
pub fn batch_keygen_deterministic(
    rho_grp: &[u8; 32],
    d: &[u8; 32],
    z: &[u8; 32],
) -> (BatchEncapsKey, BatchDecapsKey) {
    let mut g = sha3_512(&[d, rho_grp, &[DOM_PQ_BATCH_GRP as u8]]);
    let mut sigma = [0u8; 32];
    sigma.copy_from_slice(&g[32..64]);
    ct_ops::secure_zeroize_bytes(&mut g);

    let (t_bytes, s_bytes) = kpke_keygen_from_seeds(rho_grp, &sigma);
    ct_ops::secure_zeroize_bytes(&mut sigma);

    (
        BatchEncapsKey { bytes: t_bytes },
        BatchDecapsKey {
            dk_pke: s_bytes,
            ek: t_bytes,
            rho_grp: *rho_grp,
            z: *z,
        },
    )
}

fn prf_cbd2_u32(coin: &[u8; 32], idx: u32) -> [i16; N] {
    let mut buf = [0u8; 128];
    shake256_into(&[coin, &idx.to_le_bytes()], &mut buf);
    let p = sample_cbd2(&buf);
    ct_ops::secure_zeroize_bytes(&mut buf);
    p
}

/// Computes shared $c_1$ (`1,408 B`) and NTT-domain ephemeral vector $\hat{\mathbf{y}}$ from `coin`.
fn compute_shared_c1(rho_grp: &[u8; 32], coin: &[u8; 32]) -> ([u8; BATCH_C1_LEN], [[i16; N]; K]) {
    let mut y_hat = [[0i16; N]; K];
    let mut e1 = [[0i16; N]; K];
    for i in 0..K {
        y_hat[i] = prf_cbd2(coin, i as u8);
        fwd_ntt(&mut y_hat[i]);
        e1[i] = prf_cbd2(coin, (K + i) as u8);
    }

    let mut c1 = [0u8; BATCH_C1_LEN];
    for i in 0..K {
        let mut row_a_t = [[0i16; N]; K];
        for j in 0..K {
            row_a_t[j] = sample_ntt(rho_grp, i as u8, j as u8);
        }
        let mut u_i = ntt_dot_inv(&row_a_t, &y_hat);
        poly_add_assign(&mut u_i, &e1[i]);
        encode_poly11_compressed(&u_i, &mut c1[352 * i..352 * (i + 1)]);
        zeroize_poly(&mut u_i);
    }
    zeroize_polyvec(&mut e1);
    (c1, y_hat)
}

fn compute_recipient_c2(
    ek_bytes: &[u8; BATCH_EK_LEN],
    y_hat: &[[i16; N]; K],
    m: &[u8; 32],
    coin: &[u8; 32],
    recipient_idx: u32,
) -> Result<[u8; BATCH_C2_LEN], PqError> {
    let prf_idx = recipient_idx.checked_add(8).ok_or(PqError::InvalidParameter)?;
    let mut t_hat = [[0i16; N]; K];
    for i in 0..K {
        t_hat[i] = decode_poly12(&ek_bytes[384 * i..384 * (i + 1)]);
    }
    let mut e2 = prf_cbd2_u32(coin, prf_idx);
    let mut mu = decode_msg_poly(m);
    let mut v = ntt_dot_inv(&t_hat, y_hat);
    poly_add_assign(&mut v, &e2);
    poly_add_assign(&mut v, &mu);

    let mut c2 = [0u8; BATCH_C2_LEN];
    encode_poly5_compressed(&v, &mut c2);

    zeroize_poly(&mut e2);
    zeroize_poly(&mut mu);
    zeroize_poly(&mut v);
    Ok(c2)
}

/// Zero-allocation multi-recipient broadcast encapsulation (`1,408 + 160 * M` bytes).
///
/// Writes `c2_out[i]` (`160 B`) for each recipient `i in 0..recipients.len()` and returns
/// `(SharedSecret, c1[1408])`.
pub fn batch_encaps_deterministic(
    rho_grp: &[u8; 32],
    recipients: &[BatchEncapsKey],
    m: &[u8; 32],
    c2_out: &mut [[u8; BATCH_C2_LEN]],
) -> Result<(SharedSecret, [u8; BATCH_C1_LEN]), PqError> {
    if recipients.is_empty()
        || recipients.len() > MAX_BATCH_RECIPIENTS
        || recipients.len() != c2_out.len()
    {
        return Err(PqError::InvalidParameter);
    }
    for ek in recipients {
        validate_t_hat_bytes(ek.as_bytes())?;
    }
    for i in 0..recipients.len() {
        for j in (i + 1)..recipients.len() {
            if recipients[i] == recipients[j] {
                return Err(PqError::InvalidParameter);
            }
        }
    }

    let h_grp = compute_group_digest(rho_grp, recipients);
    let mut kr = sha3_512(&[m, &h_grp]);
    let mut k_bar = [0u8; 32];
    let mut coin = [0u8; 32];
    k_bar.copy_from_slice(&kr[..32]);
    coin.copy_from_slice(&kr[32..64]);
    ct_ops::secure_zeroize_bytes(&mut kr);

    let (c1, mut y_hat) = compute_shared_c1(rho_grp, &coin);
    for (idx, ek) in recipients.iter().enumerate() {
        c2_out[idx] = compute_recipient_c2(ek.as_bytes(), &y_hat, m, &coin, idx as u32)?;
    }

    zeroize_polyvec(&mut y_hat);
    ct_ops::secure_zeroize_bytes(&mut coin);

    let h_c1 = sha3_256(&[&c1]);
    let h_c2_all = compute_c2_all_digest(c2_out);
    let mut ss = [0u8; 32];
    shake256_into(&[&k_bar, &h_c1, &h_c2_all, &h_grp], &mut ss);
    ct_ops::secure_zeroize_bytes(&mut k_bar);

    Ok((SharedSecret::from_bytes(ss), c1))
}

/// Computes `H_c2_all = SHA3-256(c2_0 || ... || c2_{M-1})` over the full ciphertext vector.
fn compute_c2_all_digest(c2_all: &[[u8; BATCH_C2_LEN]]) -> [u8; 32] {
    let mut sp = KeccakSponge::<136, 0x06>::new();
    for c2 in c2_all {
        sp.absorb(c2);
    }
    let mut out = [0u8; 32];
    sp.squeeze(&mut out);
    out
}

/// Constant-time multi-recipient decapsulation for recipient `recipient_idx` with $\text{FO}^\perp$
/// implicit rejection and full-vector `H_c2_all = SHA3-256(c2_0 || ... || c2_{M-1})` binding
/// (blocks group key-mismatch / partitioning attacks).
pub fn batch_decaps(
    dk: &BatchDecapsKey,
    recipients: &[BatchEncapsKey],
    recipient_idx: u32,
    c1: &[u8; BATCH_C1_LEN],
    c2_all: &[[u8; BATCH_C2_LEN]],
) -> Result<SharedSecret, PqError> {
    let idx = recipient_idx as usize;
    if recipients.is_empty()
        || recipients.len() > MAX_BATCH_RECIPIENTS
        || recipients.len() != c2_all.len()
        || idx >= recipients.len()
    {
        return Err(PqError::InvalidParameter);
    }
    for i in 0..recipients.len() {
        for j in (i + 1)..recipients.len() {
            if recipients[i] == recipients[j] {
                return Err(PqError::InvalidParameter);
            }
        }
    }
    if !ct_ops::ct_eq_slice(&dk.ek, recipients[idx].as_bytes()) {
        return Err(PqError::InvalidPublicKey);
    }
    let h_grp = compute_group_digest(&dk.rho_grp, recipients);
    let c2_i = &c2_all[idx];

    let mut m_p = kpke_decrypt_raw(&dk.dk_pke, c1, c2_i);
    let mut kr = sha3_512(&[&m_p, &h_grp]);
    let mut k_p = [0u8; 32];
    let mut coin_p = [0u8; 32];
    k_p.copy_from_slice(&kr[..32]);
    coin_p.copy_from_slice(&kr[32..64]);
    ct_ops::secure_zeroize_bytes(&mut kr);

    let (c1_p, mut y_hat_p) = compute_shared_c1(&dk.rho_grp, &coin_p);
    let c2_p = compute_recipient_c2(&dk.ek, &y_hat_p, &m_p, &coin_p, recipient_idx)?;
    zeroize_polyvec(&mut y_hat_p);

    let ok_c1 = ct_ops::ct_eq_slice(&c1_p, c1) as u8;
    let ok_c2 = ct_ops::ct_eq_slice(&c2_p, c2_i) as u8;
    let is_valid = ok_c1 & ok_c2;

    let h_c1 = sha3_256(&[c1]);
    let h_c2_all = compute_c2_all_digest(c2_all);

    let mut ss_ok = [0u8; 32];
    shake256_into(&[&k_p, &h_c1, &h_c2_all, &h_grp], &mut ss_ok);

    let mut ss_rej = [0u8; 32];
    shake256_into(&[&dk.z, &h_c1, &h_c2_all, &h_grp], &mut ss_rej);

    let ss = ct_select_32(is_valid, &ss_ok, &ss_rej);

    ct_ops::secure_zeroize_bytes(&mut m_p);
    ct_ops::secure_zeroize_bytes(&mut k_p);
    ct_ops::secure_zeroize_bytes(&mut coin_p);
    ct_ops::secure_zeroize_bytes(&mut ss_ok);
    ct_ops::secure_zeroize_bytes(&mut ss_rej);

    Ok(SharedSecret::from_bytes(ss))
}
