//! Pure `#![no_std]` zero-dependency NIST FIPS 203 ML-KEM-1024 (Category 5) implementation.
//!
//! - Exact parameters: $n=256, q=3329, k=4, \eta_1=2, \eta_2=2, d_u=11, d_v=5$.
//! - Mandatory FIPS 203 encapsulation key modulus check (`ek` 12-bit coeffs strictly `< 3329`).
//! - Constant-time Fujisaki-Okamoto implicit rejection ($\text{FO}^\perp$).
//! - RAII volatile/fenced zeroization on `DecapsulationKey`, `SharedSecret`, and stack secrets.

use core::sync::atomic::{compiler_fence, Ordering};

use nibblx512::ct_ops;

use crate::ntt::{
    barrett_reduce, compress_d, ct_select_32, decompress_d, inv_ntt, ntt as fwd_ntt,
    poly_add_assign, poly_basemul_mont, poly_from_mont_inv, to_canonical, Q,
};
use crate::sha3::{sha3_256, sha3_512, shake256_into, Shake128};
use crate::PqError;

pub const K: usize = 4;
pub const N: usize = 256;
pub const EK_LEN: usize = 384 * K + 32; // 1,568 bytes
pub const DK_LEN: usize = 768 * K + 96; // 3,168 bytes
pub const CT_LEN: usize = 32 * (11 * K + 5); // 1,568 bytes
pub const SS_LEN: usize = 32;

pub(crate) type Poly = [i16; N];
pub(crate) type PolyVec = [Poly; K];

#[allow(unsafe_code)]
#[inline(never)]
pub(crate) fn zeroize_poly(p: &mut Poly) {
    for c in p.iter_mut() {
        // SAFETY: `c` is a valid, aligned, exclusively borrowed `&mut i16`.
        unsafe {
            core::ptr::write_volatile(c, 0i16);
        }
    }
    compiler_fence(Ordering::SeqCst);
}

#[inline(never)]
pub(crate) fn zeroize_polyvec(v: &mut PolyVec) {
    for p in v.iter_mut() {
        zeroize_poly(p);
    }
}

/// ML-KEM-1024 Encapsulation Key (`1,568` bytes).
#[derive(Clone, PartialEq, Eq)]
pub struct EncapsulationKey {
    bytes: [u8; EK_LEN],
}

impl EncapsulationKey {
    /// Validates the FIPS 203 encapsulation key modulus check (every 12-bit decoded coefficient
    /// in `bytes[0..1536]` must be strictly `< 3329`).
    pub fn from_bytes(bytes: [u8; EK_LEN]) -> Result<Self, PqError> {
        validate_t_hat_bytes(&bytes[..384 * K])?;
        Ok(Self { bytes })
    }

    pub fn as_bytes(&self) -> &[u8; EK_LEN] {
        &self.bytes
    }
}

/// ML-KEM-1024 Decapsulation Key (`3,168` bytes) with RAII zeroization on Drop.
pub struct DecapsulationKey {
    bytes: [u8; DK_LEN],
}

impl DecapsulationKey {
    /// Validates FIPS 203 Section 7.3 decapsulation key consistency:
    /// 1. Embedded encapsulation key coefficients in `bytes[1536..3072]` are strictly `< 3329`.
    /// 2. Embedded `H(ek)` at `bytes[3104..3136]` equals `SHA3-256(bytes[1536..3104])` in constant time.
    pub fn from_bytes(bytes: [u8; DK_LEN]) -> Result<Self, PqError> {
        validate_t_hat_bytes(&bytes[1536..3072])?;
        let expected_h = sha3_256(&[&bytes[1536..3104]]);
        if !ct_ops::ct_eq_slice(&expected_h, &bytes[3104..3136]) {
            return Err(PqError::InvalidSecretKey);
        }
        Ok(Self { bytes })
    }

    #[cfg(feature = "audit")]
    pub(crate) fn from_bytes_unchecked(bytes: [u8; DK_LEN]) -> Self {
        Self { bytes }
    }

    pub fn as_bytes(&self) -> &[u8; DK_LEN] {
        &self.bytes
    }
}

impl Drop for DecapsulationKey {
    fn drop(&mut self) {
        ct_ops::secure_zeroize_bytes(&mut self.bytes);
    }
}

/// 256-bit ML-KEM-1024 Shared Secret (`32` bytes) with RAII zeroization on Drop.
#[derive(PartialEq, Eq)]
pub struct SharedSecret {
    bytes: [u8; SS_LEN],
}

impl SharedSecret {
    pub fn from_bytes(bytes: [u8; SS_LEN]) -> Self {
        Self { bytes }
    }

    pub fn as_bytes(&self) -> &[u8; SS_LEN] {
        &self.bytes
    }
}

impl Drop for SharedSecret {
    fn drop(&mut self) {
        ct_ops::secure_zeroize_bytes(&mut self.bytes);
    }
}

/// Validates that all `4 * 256` 12-bit encoded coefficients in `t_bytes` (`1,536 B`) are `< 3329`.
pub(crate) fn validate_t_hat_bytes(t_bytes: &[u8]) -> Result<(), PqError> {
    if t_bytes.len() != 384 * K {
        return Err(PqError::InvalidPublicKey);
    }
    for chunk in t_bytes.as_chunks::<3>().0 {
        let d0 = (chunk[0] as u16) | (((chunk[1] & 0x0F) as u16) << 8);
        let d1 = ((chunk[1] >> 4) as u16) | ((chunk[2] as u16) << 4);
        if d0 >= (Q as u16) || d1 >= (Q as u16) {
            return Err(PqError::InvalidPublicKey);
        }
    }
    Ok(())
}

/// FIPS 203 Algorithm 7: `SampleNTT(rho || col_j || row_i)` via SHAKE128 (public seed only).
pub(crate) fn sample_ntt(rho: &[u8; 32], b0: u8, b1: u8) -> Poly {
    let mut xof = Shake128::new();
    xof.absorb(rho);
    xof.absorb(&[b0, b1]);
    let mut out = [0i16; N];
    let mut buf = [0u8; 168];
    let mut count = 0usize;
    while count < N {
        xof.squeeze(&mut buf);
        let mut pos = 0usize;
        while pos + 3 <= 168 && count < N {
            let d1 = (buf[pos] as u16) | (((buf[pos + 1] & 0x0F) as u16) << 8);
            let d2 = ((buf[pos + 1] >> 4) as u16) | ((buf[pos + 2] as u16) << 4);
            pos += 3;
            if d1 < (Q as u16) {
                out[count] = d1 as i16;
                count += 1;
            }
            if d2 < (Q as u16) && count < N {
                out[count] = d2 as i16;
                count += 1;
            }
        }
    }
    out
}

/// FIPS 203 Algorithm 8: `SamplePolyCBD_2` from 128 bytes of PRF output (0 branches).
pub(crate) fn sample_cbd2(buf: &[u8; 128]) -> Poly {
    let mut f = [0i16; N];
    for i in 0..N {
        let byte = buf[i >> 1];
        let nib = (byte >> (4 * (i & 1))) & 0x0F;
        let a = ((nib & 1) + ((nib >> 1) & 1)) as i16;
        let b = (((nib >> 2) & 1) + ((nib >> 3) & 1)) as i16;
        f[i] = a - b;
    }
    f
}

pub(crate) fn prf_cbd2(seed: &[u8; 32], nonce: u8) -> Poly {
    let mut buf = [0u8; 128];
    shake256_into(&[seed, &[nonce]], &mut buf);
    let p = sample_cbd2(&buf);
    ct_ops::secure_zeroize_bytes(&mut buf);
    p
}

pub(crate) fn encode_poly12(p: &Poly, out: &mut [u8]) {
    for i in 0..128 {
        let c0 = to_canonical(p[2 * i]);
        let c1 = to_canonical(p[2 * i + 1]);
        out[3 * i] = (c0 & 0xFF) as u8;
        out[3 * i + 1] = (((c0 >> 8) & 0x0F) | ((c1 & 0x0F) << 4)) as u8;
        out[3 * i + 2] = ((c1 >> 4) & 0xFF) as u8;
    }
}

pub(crate) fn decode_poly12(inp: &[u8]) -> Poly {
    let mut p = [0i16; N];
    for i in 0..128 {
        let b0 = inp[3 * i] as u16;
        let b1 = inp[3 * i + 1] as u16;
        let b2 = inp[3 * i + 2] as u16;
        p[2 * i] = (b0 | ((b1 & 0x0F) << 8)) as i16;
        p[2 * i + 1] = ((b1 >> 4) | (b2 << 4)) as i16;
    }
    p
}

pub(crate) fn encode_poly11_compressed(p: &Poly, out: &mut [u8]) {
    // 8 coefficients x 11 bits = 88 bits = 11 bytes (32 groups -> 352 bytes)
    for g in 0..32 {
        let mut t = [0u16; 8];
        for j in 0..8 {
            t[j] = compress_d::<11>(to_canonical(p[8 * g + j]));
        }
        let o = &mut out[11 * g..11 * g + 11];
        o[0] = (t[0] & 0xFF) as u8;
        o[1] = (((t[0] >> 8) & 0x07) | ((t[1] & 0x1F) << 3)) as u8;
        o[2] = (((t[1] >> 5) & 0x3F) | ((t[2] & 0x03) << 6)) as u8;
        o[3] = ((t[2] >> 2) & 0xFF) as u8;
        o[4] = (((t[2] >> 10) & 0x01) | ((t[3] & 0x7F) << 1)) as u8;
        o[5] = (((t[3] >> 7) & 0x0F) | ((t[4] & 0x0F) << 4)) as u8;
        o[6] = (((t[4] >> 4) & 0x7F) | ((t[5] & 0x01) << 7)) as u8;
        o[7] = ((t[5] >> 1) & 0xFF) as u8;
        o[8] = (((t[5] >> 9) & 0x03) | ((t[6] & 0x3F) << 2)) as u8;
        o[9] = (((t[6] >> 6) & 0x1F) | ((t[7] & 0x07) << 5)) as u8;
        o[10] = ((t[7] >> 3) & 0xFF) as u8;
    }
}

pub(crate) fn decode_poly11_decompressed(inp: &[u8]) -> Poly {
    let mut p = [0i16; N];
    for g in 0..32 {
        let b = &inp[11 * g..11 * g + 11];
        let t0 = (b[0] as u16) | (((b[1] & 0x07) as u16) << 8);
        let t1 = ((b[1] >> 3) as u16) | (((b[2] & 0x3F) as u16) << 5);
        let t2 = ((b[2] >> 6) as u16) | ((b[3] as u16) << 2) | (((b[4] & 0x01) as u16) << 10);
        let t3 = ((b[4] >> 1) as u16) | (((b[5] & 0x0F) as u16) << 7);
        let t4 = ((b[5] >> 4) as u16) | (((b[6] & 0x7F) as u16) << 4);
        let t5 = ((b[6] >> 7) as u16) | ((b[7] as u16) << 1) | (((b[8] & 0x03) as u16) << 9);
        let t6 = ((b[8] >> 2) as u16) | (((b[9] & 0x1F) as u16) << 6);
        let t7 = ((b[9] >> 5) as u16) | ((b[10] as u16) << 3);
        let ts = [t0, t1, t2, t3, t4, t5, t6, t7];
        for j in 0..8 {
            p[8 * g + j] = decompress_d::<11>(ts[j]);
        }
    }
    p
}

pub(crate) fn encode_poly5_compressed(p: &Poly, out: &mut [u8]) {
    // 8 coefficients x 5 bits = 40 bits = 5 bytes (32 groups -> 160 bytes)
    for g in 0..32 {
        let mut t = [0u16; 8];
        for j in 0..8 {
            t[j] = compress_d::<5>(to_canonical(p[8 * g + j]));
        }
        let o = &mut out[5 * g..5 * g + 5];
        o[0] = (t[0] | (t[1] << 5)) as u8;
        o[1] = ((t[1] >> 3) | (t[2] << 2) | (t[3] << 7)) as u8;
        o[2] = ((t[3] >> 1) | (t[4] << 4)) as u8;
        o[3] = ((t[4] >> 4) | (t[5] << 1) | (t[6] << 6)) as u8;
        o[4] = ((t[6] >> 2) | (t[7] << 3)) as u8;
    }
}

pub(crate) fn decode_poly5_decompressed(inp: &[u8]) -> Poly {
    let mut p = [0i16; N];
    for g in 0..32 {
        let b = &inp[5 * g..5 * g + 5];
        let t0 = (b[0] & 0x1F) as u16;
        let t1 = (((b[0] >> 5) | ((b[1] & 0x03) << 3)) & 0x1F) as u16;
        let t2 = ((b[1] >> 2) & 0x1F) as u16;
        let t3 = (((b[1] >> 7) | ((b[2] & 0x0F) << 1)) & 0x1F) as u16;
        let t4 = (((b[2] >> 4) | ((b[3] & 0x01) << 4)) & 0x1F) as u16;
        let t5 = ((b[3] >> 1) & 0x1F) as u16;
        let t6 = (((b[3] >> 6) | ((b[4] & 0x07) << 2)) & 0x1F) as u16;
        let t7 = ((b[4] >> 3) & 0x1F) as u16;
        let ts = [t0, t1, t2, t3, t4, t5, t6, t7];
        for j in 0..8 {
            p[8 * g + j] = decompress_d::<5>(ts[j]);
        }
    }
    p
}

pub(crate) fn decode_msg_poly(m: &[u8; 32]) -> Poly {
    let mut p = [0i16; N];
    for i in 0..32 {
        for j in 0..8 {
            let bit = ((m[i] >> j) & 1) as u16;
            p[8 * i + j] = decompress_d::<1>(bit);
        }
    }
    p
}

pub(crate) fn encode_msg_poly(p: &Poly) -> [u8; 32] {
    let mut m = [0u8; 32];
    for i in 0..32 {
        let mut byte = 0u8;
        for j in 0..8 {
            let bit = compress_d::<1>(to_canonical(p[8 * i + j])) as u8;
            byte |= bit << j;
        }
        m[i] = byte;
    }
    m
}

pub(crate) fn ntt_dot_inv(u_hat: &PolyVec, v_hat: &PolyVec) -> Poly {
    let mut acc = [0i16; N];
    let mut tmp = [0i16; N];
    for j in 0..K {
        poly_basemul_mont(&u_hat[j], &v_hat[j], &mut tmp);
        poly_add_assign(&mut acc, &tmp);
    }
    zeroize_poly(&mut tmp);
    inv_ntt(&mut acc);
    acc
}

/// FIPS 203 `K-PKE.KeyGen` with explicit `(rho, sigma)` (shared by single & batched keygen).
pub(crate) fn kpke_keygen_from_seeds(
    rho: &[u8; 32],
    sigma: &[u8; 32],
) -> ([u8; 384 * K], [u8; 384 * K]) {
    let mut s_hat = [[0i16; N]; K];
    let mut e_hat = [[0i16; N]; K];
    for i in 0..K {
        s_hat[i] = prf_cbd2(sigma, i as u8);
        fwd_ntt(&mut s_hat[i]);
        e_hat[i] = prf_cbd2(sigma, (K + i) as u8);
        fwd_ntt(&mut e_hat[i]);
    }

    let mut t_bytes = [0u8; 384 * K];
    let mut s_bytes = [0u8; 384 * K];
    let mut tmp = [0i16; N];
    for i in 0..K {
        let mut acc = [0i16; N];
        for j in 0..K {
            let a_ij = sample_ntt(rho, j as u8, i as u8);
            poly_basemul_mont(&a_ij, &s_hat[j], &mut tmp);
            poly_add_assign(&mut acc, &tmp);
        }
        poly_from_mont_inv(&mut acc);
        poly_add_assign(&mut acc, &e_hat[i]);
        encode_poly12(&acc, &mut t_bytes[384 * i..384 * (i + 1)]);
        encode_poly12(&s_hat[i], &mut s_bytes[384 * i..384 * (i + 1)]);
        zeroize_poly(&mut acc);
    }
    zeroize_poly(&mut tmp);
    zeroize_polyvec(&mut s_hat);
    zeroize_polyvec(&mut e_hat);
    (t_bytes, s_bytes)
}

fn kpke_encrypt(ek: &[u8; EK_LEN], m: &[u8; 32], r_seed: &[u8; 32]) -> [u8; CT_LEN] {
    let mut t_hat = [[0i16; N]; K];
    for i in 0..K {
        t_hat[i] = decode_poly12(&ek[384 * i..384 * (i + 1)]);
    }
    let mut rho = [0u8; 32];
    rho.copy_from_slice(&ek[384 * K..EK_LEN]);

    let mut y_hat = [[0i16; N]; K];
    let mut e1 = [[0i16; N]; K];
    for i in 0..K {
        y_hat[i] = prf_cbd2(r_seed, i as u8);
        fwd_ntt(&mut y_hat[i]);
        e1[i] = prf_cbd2(r_seed, (K + i) as u8);
    }
    let mut e2 = prf_cbd2(r_seed, (2 * K) as u8);

    let mut ct = [0u8; CT_LEN];
    for i in 0..K {
        let mut row_a_t = [[0i16; N]; K];
        for j in 0..K {
            row_a_t[j] = sample_ntt(&rho, i as u8, j as u8);
        }
        let mut u_i = ntt_dot_inv(&row_a_t, &y_hat);
        poly_add_assign(&mut u_i, &e1[i]);
        encode_poly11_compressed(&u_i, &mut ct[352 * i..352 * (i + 1)]);
        zeroize_poly(&mut u_i);
    }

    let mut mu = decode_msg_poly(m);
    let mut v = ntt_dot_inv(&t_hat, &y_hat);
    poly_add_assign(&mut v, &e2);
    poly_add_assign(&mut v, &mu);
    encode_poly5_compressed(&v, &mut ct[352 * K..CT_LEN]);

    zeroize_polyvec(&mut y_hat);
    zeroize_polyvec(&mut e1);
    zeroize_poly(&mut e2);
    zeroize_poly(&mut mu);
    zeroize_poly(&mut v);
    ct
}

pub(crate) fn kpke_decrypt_raw(dk_pke: &[u8], c1: &[u8; 352 * K], c2: &[u8; 160]) -> [u8; 32] {
    let mut u_hat = [[0i16; N]; K];
    let mut s_hat = [[0i16; N]; K];
    for i in 0..K {
        u_hat[i] = decode_poly11_decompressed(&c1[352 * i..352 * (i + 1)]);
        fwd_ntt(&mut u_hat[i]);
        s_hat[i] = decode_poly12(&dk_pke[384 * i..384 * (i + 1)]);
    }
    let mut v = decode_poly5_decompressed(c2);
    let mut su = ntt_dot_inv(&s_hat, &u_hat);
    let mut w = [0i16; N];
    for c in 0..N {
        w[c] = barrett_reduce(v[c] - su[c]);
    }
    let m = encode_msg_poly(&w);

    zeroize_polyvec(&mut u_hat);
    zeroize_polyvec(&mut s_hat);
    zeroize_poly(&mut v);
    zeroize_poly(&mut su);
    zeroize_poly(&mut w);
    m
}

/// FIPS 203 Algorithm 16: `ML-KEM.KeyGen_internal(d, z)` for ML-KEM-1024 (`k = 4`).
pub fn keygen_deterministic(d: &[u8; 32], z: &[u8; 32]) -> (EncapsulationKey, DecapsulationKey) {
    let mut g_out = sha3_512(&[d, &[K as u8]]);
    let mut rho = [0u8; 32];
    let mut sigma = [0u8; 32];
    rho.copy_from_slice(&g_out[..32]);
    sigma.copy_from_slice(&g_out[32..64]);
    ct_ops::secure_zeroize_bytes(&mut g_out);

    let (t_bytes, mut s_bytes) = kpke_keygen_from_seeds(&rho, &sigma);
    ct_ops::secure_zeroize_bytes(&mut sigma);

    let mut ek_bytes = [0u8; EK_LEN];
    ek_bytes[..384 * K].copy_from_slice(&t_bytes);
    ek_bytes[384 * K..EK_LEN].copy_from_slice(&rho);

    let h_ek = sha3_256(&[&ek_bytes]);

    let mut dk_bytes = [0u8; DK_LEN];
    dk_bytes[..1536].copy_from_slice(&s_bytes);
    dk_bytes[1536..3104].copy_from_slice(&ek_bytes);
    dk_bytes[3104..3136].copy_from_slice(&h_ek);
    dk_bytes[3136..3168].copy_from_slice(z);
    ct_ops::secure_zeroize_bytes(&mut s_bytes);

    (
        EncapsulationKey { bytes: ek_bytes },
        DecapsulationKey { bytes: dk_bytes },
    )
}

/// FIPS 203 Algorithm 17: `ML-KEM.Encaps_internal(ek, m)` (validates `ek` modulus check).
pub fn encaps_deterministic(
    ek: &EncapsulationKey,
    m: &[u8; 32],
) -> Result<(SharedSecret, [u8; CT_LEN]), PqError> {
    validate_t_hat_bytes(&ek.bytes[..384 * K])?;
    let h_ek = sha3_256(&[&ek.bytes]);
    let mut kr = sha3_512(&[m, &h_ek]);
    let mut k_bar = [0u8; 32];
    let mut r_seed = [0u8; 32];
    k_bar.copy_from_slice(&kr[..32]);
    r_seed.copy_from_slice(&kr[32..64]);
    ct_ops::secure_zeroize_bytes(&mut kr);

    let ct = kpke_encrypt(&ek.bytes, m, &r_seed);
    ct_ops::secure_zeroize_bytes(&mut r_seed);

    Ok((SharedSecret { bytes: k_bar }, ct))
}

/// FIPS 203 Algorithm 18: `ML-KEM.Decaps_internal(dk, ct)` with constant-time implicit rejection.
pub fn decaps(dk: &DecapsulationKey, ct: &[u8; CT_LEN]) -> SharedSecret {
    let dk_pke = &dk.bytes[..1536];
    let ek_slice = &dk.bytes[1536..3104];
    let h_ek = &dk.bytes[3104..3136];
    let z = &dk.bytes[3136..3168];

    let mut c1 = [0u8; 352 * K];
    let mut c2 = [0u8; 160];
    c1.copy_from_slice(&ct[..352 * K]);
    c2.copy_from_slice(&ct[352 * K..CT_LEN]);

    let mut m_p = kpke_decrypt_raw(dk_pke, &c1, &c2);
    let mut kr = sha3_512(&[&m_p, h_ek]);
    let mut k_p = [0u8; 32];
    let mut r_p = [0u8; 32];
    k_p.copy_from_slice(&kr[..32]);
    r_p.copy_from_slice(&kr[32..64]);
    ct_ops::secure_zeroize_bytes(&mut kr);

    let mut ek_arr = [0u8; EK_LEN];
    ek_arr.copy_from_slice(ek_slice);
    let ct_p = kpke_encrypt(&ek_arr, &m_p, &r_p);

    let mut k_rej = [0u8; 32];
    shake256_into(&[z, ct], &mut k_rej);

    let is_valid = ct_ops::ct_eq_slice(&ct_p, ct) as u8;
    let ss = ct_select_32(is_valid, &k_p, &k_rej);

    ct_ops::secure_zeroize_bytes(&mut m_p);
    ct_ops::secure_zeroize_bytes(&mut k_p);
    ct_ops::secure_zeroize_bytes(&mut r_p);
    ct_ops::secure_zeroize_bytes(&mut k_rej);

    SharedSecret { bytes: ss }
}
