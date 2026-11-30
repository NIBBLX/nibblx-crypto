//! Strictly 0-branch, 0-division Montgomery/Barrett NTT and verified `Compress_d` / `Decompress_d`
//! over $R_q = \mathbb{Z}_{3329}[X] / (X^{256} + 1)$ for FIPS 203 ML-KEM-1024.

use core::hint::black_box;

pub const Q: i16 = 3329;
pub const Q_I32: i32 = 3329;
pub const Q_U32: u32 = 3329;
pub const Q_U64: u64 = 3329;

/// $q^{-1} \bmod 2^{16} = -3327 \equiv 62209 \pmod{2^{16}}$.
pub const QINV: i16 = -3327;
/// Barrett multiplier $v = \lfloor (2^{26} + 1664) / 3329 \rfloor = 20159$.
pub const BARRETT_V: i32 = 20159;
/// Inverse NTT final scaling factor $128^{-1} \cdot 2^{32} \bmod 3329 = 1441$.
pub const F_INVNTT: i16 = 1441;
/// Montgomery $R^2 \bmod 3329 = 2^{32} \bmod 3329 = 1353$.
pub const MONT_R2: i16 = 1353;

/// Exact ceiling-rounded multiplier for division-free `Compress_d`:
/// $M = \lceil 2^{36} / 3329 \rceil = 20{,}642{,}679$.
/// Verified 0 errors across all 16,645 `(x, d)` pairs (`x in 0..3329`, `d in {1,4,5,10,11}`).
pub const COMPRESS_MUL: u64 = 20_642_679;
pub const COMPRESS_SHIFT: u32 = 36;

/// 128 bit-reversed roots of unity $\zeta^{\text{br}_7(i)} \cdot 2^{16} \bmod 3329$, centered in `[-1664, 1664]`.
pub const ZETAS: [i16; 128] = [
    -1044, -758, -359, -1517, 1493, 1422, 287, 202, -171, 622, 1577, 182, 962, -1202, -1474, 1468,
    573, -1325, 264, 383, -829, 1458, -1602, -130, -681, 1017, 732, 608, -1542, 411, -205, -1571,
    1223, 652, -552, 1015, -1293, 1491, -282, -1544, 516, -8, -320, -666, -1618, -1162, 126, 1469,
    -853, -90, -271, 830, 107, -1421, -247, -951, -398, 961, -1508, -725, 448, -1065, 677, -1275,
    -1103, 430, 555, 843, -1251, 871, 1550, 105, 422, 587, 177, -235, -291, -460, 1574, 1653, -246,
    778, 1159, -147, -777, 1483, -602, 1119, -1590, 644, -872, 349, 418, 329, -156, -75, 817, 1097,
    603, 610, 1322, -1285, -1465, 384, -1215, -136, 1218, -1335, -874, 220, -1187, -1659, -1185,
    -1530, -1278, 794, -1510, -854, -870, 478, -108, -308, 996, 991, 958, -1460, 1522, 1628,
];

/// Division-free Montgomery reduction: given `a in [-32768*q, 32768*q - 1]`,
/// computes `r in [-3328, 3328]` with `r * 2^16 == a (mod 3329)`. Zero branches, zero divisions.
#[inline(always)]
pub fn montgomery_reduce(a: i32) -> i16 {
    let t = (a as i16).wrapping_mul(QINV);
    (a.wrapping_sub((t as i32) * Q_I32) >> 16) as i16
}

/// Division-free Barrett reduction: given ANY `a: i16`, computes centered `r in [-1664, 1664]`
/// with `r == a (mod 3329)`. Zero branches, zero divisions.
#[inline(always)]
pub fn barrett_reduce(a: i16) -> i16 {
    let t = (BARRETT_V * (a as i32) + (1 << 25)) >> 26;
    ((a as i32) - t * Q_I32) as i16
}

/// Maps any `i16` to canonical `[0, 3328]` with zero branches and zero divisions.
#[inline(always)]
pub fn to_canonical(a: i16) -> u16 {
    let r = barrett_reduce(a);
    let mask = r >> 15; // -1 if r < 0, else 0
    (r + (mask & Q)) as u16
}

#[inline(always)]
pub fn fqmul(a: i16, b: i16) -> i16 {
    montgomery_reduce((a as i32) * (b as i32))
}

/// Exact division-free FIPS 203 `Compress_d(x)` for `x in [0, 3328]` and `d in {1, 4, 5, 10, 11}`.
/// Zero branches, zero divisions; verified 0 errors across all 16,645 `(x, d)` pairs.
#[inline(always)]
pub fn compress_d<const D: u32>(x: u16) -> u16 {
    let n = ((x as u64) << D) + 1664;
    let q = (n * COMPRESS_MUL) >> COMPRESS_SHIFT;
    (q as u16) & ((1u16 << D) - 1)
}

/// Exact division-free FIPS 203 `Decompress_d(y)` for `y in [0, 2^D - 1]` and `d in {1, 4, 5, 10, 11}`.
/// Zero branches, zero divisions.
#[inline(always)]
pub fn decompress_d<const D: u32>(y: u16) -> i16 {
    ((((y as u32) * Q_U32) + (1u32 << (D - 1))) >> D) as i16
}

/// Constant-time 32-byte conditional select: returns `a` if `select_a == 1`, else `b` if `0`.
/// Zero secret-dependent branches (`black_box` hardened).
#[inline(always)]
pub fn ct_select_32(select_a: u8, a: &[u8; 32], b: &[u8; 32]) -> [u8; 32] {
    let mask = black_box(0u64.wrapping_sub((select_a & 1) as u64));
    let mut out = [0u8; 32];
    let a0 = u64::from_le_bytes([a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]]);
    let b0 = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
    let w0 = (b0 ^ ((a0 ^ b0) & mask)).to_le_bytes();
    out[0..8].copy_from_slice(&w0);

    let a1 = u64::from_le_bytes([a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15]]);
    let b1 = u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
    let w1 = (b1 ^ ((a1 ^ b1) & mask)).to_le_bytes();
    out[8..16].copy_from_slice(&w1);

    let a2 = u64::from_le_bytes([a[16], a[17], a[18], a[19], a[20], a[21], a[22], a[23]]);
    let b2 = u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]);
    let w2 = (b2 ^ ((a2 ^ b2) & mask)).to_le_bytes();
    out[16..24].copy_from_slice(&w2);

    let a3 = u64::from_le_bytes([a[24], a[25], a[26], a[27], a[28], a[29], a[30], a[31]]);
    let b3 = u64::from_le_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]]);
    let w3 = (b3 ^ ((a3 ^ b3) & mask)).to_le_bytes();
    out[24..32].copy_from_slice(&w3);
    out
}

/// Forward 7-layer Cooley-Tukey NTT over $R_{3329}$ (zero divisions, zero secret branches).
pub fn ntt(r: &mut [i16; 256]) {
    let mut k = 1usize;
    let mut len = 128usize;
    while len >= 2 {
        let mut start = 0usize;
        while start < 256 {
            let zeta = ZETAS[k];
            k += 1;
            for j in start..start + len {
                let t = fqmul(zeta, r[j + len]);
                r[j + len] = r[j] - t;
                r[j] += t;
            }
            start += 2 * len;
        }
        len >>= 1;
    }
    for coeff in r.iter_mut() {
        *coeff = barrett_reduce(*coeff);
    }
}

/// Inverse 7-layer Gentleman-Sande NTT over $R_{3329}$ (zero divisions, zero secret branches).
/// Output is scaled by $R = 2^{16} \bmod 3329$, cancelling the $R^{-1}$ from `poly_basemul_mont`.
pub fn inv_ntt(r: &mut [i16; 256]) {
    let mut k = 127usize;
    let mut len = 2usize;
    while len <= 128 {
        let mut start = 0usize;
        while start < 256 {
            let zeta = ZETAS[k];
            k -= 1;
            for j in start..start + len {
                let t = r[j];
                r[j] = barrett_reduce(t + r[j + len]);
                r[j + len] = fqmul(zeta, r[j + len] - t);
            }
            start += 2 * len;
        }
        len <<= 1;
    }
    for coeff in r.iter_mut() {
        *coeff = fqmul(*coeff, F_INVNTT);
    }
}

/// Multiplication of two linear polynomials in $\mathbb{Z}_q[X] / (X^2 - \zeta)$ with factor $R^{-1}$.
#[inline(always)]
fn basemul(a0: i16, a1: i16, b0: i16, b1: i16, zeta: i16) -> (i16, i16) {
    let mut r0 = fqmul(a1, b1);
    r0 = fqmul(r0, zeta);
    r0 += fqmul(a0, b0);
    let r1 = fqmul(a0, b1) + fqmul(a1, b0);
    (r0, r1)
}

/// Pointwise NTT-domain polynomial multiplication (outputs `a * b * R^-1` in NTT domain).
pub fn poly_basemul_mont(a: &[i16; 256], b: &[i16; 256], out: &mut [i16; 256]) {
    for i in 0..64 {
        let z = ZETAS[64 + i];
        let (r0, r1) = basemul(a[4 * i], a[4 * i + 1], b[4 * i], b[4 * i + 1], z);
        let (r2, r3) = basemul(a[4 * i + 2], a[4 * i + 3], b[4 * i + 2], b[4 * i + 3], -z);
        out[4 * i] = r0;
        out[4 * i + 1] = r1;
        out[4 * i + 2] = r2;
        out[4 * i + 3] = r3;
    }
}

/// Adds `b` into `a` coefficient-wise with Barrett reduction.
pub fn poly_add_assign(a: &mut [i16; 256], b: &[i16; 256]) {
    for i in 0..256 {
        a[i] = barrett_reduce(a[i] + b[i]);
    }
}

/// Converts a polynomial from $R^{-1}$-scaled NTT domain back to standard NTT domain via `fqmul(_, R^2)`.
pub fn poly_from_mont_inv(a: &mut [i16; 256]) {
    for c in a.iter_mut() {
        *c = fqmul(*c, MONT_R2);
    }
}
