//! Verified v4.0.0 ("Sovereign") zero-spill Scalar backend:
//! - Double-Rotate ARX ($\mathcal{A}_{v3}$)
//! - `CT-MR2_v4`: PF1 `W0 = Y + ROR(Y, 17)`, asymmetric odd-shift `W1 = W0 + (W0 >> 1)`,
//!   `W2 = W1 ^ (W1 >> 11)`, 5-step SHL-fold `(32, 16, 8, 4, 2)`, and `black_box`-hardened `SAR 63`
//! - 3-scratch in-place Split-Chi ($\chi_{5,3}$) + non-affine $\pi_{v3}$
//! - $P_{16}$, $P_{20}$, and $P_{32}$ compiled once via `#[inline(never)]` (fast LLVM builds)
//!   sharing identical `macro_rules!` bodies with exported `#[cfg(feature = "audit")]` symbols.

use core::hint::black_box;

use crate::constants::{
    ARX_RHO, ARX_SIGMA, CT_MR2_V4_ADD_SHR, CT_MR2_V4_XOR_SHR, MORPH_BASE_ROT, MORPH_STRIDE_0,
    MORPH_STRIDE_1, PREFOLD_ROT, RC,
};
use crate::state::{MorphicState, SoaState4};

/// 4-way interleaved `CT-MR2_v4` (eliminates gamma=2 RX parity bias) + `black_box`-hardened SAR 63.
#[inline(always)]
fn ct_mr2_v4_quad(
    x0: &mut u64,
    x1: &mut u64,
    x2: &mut u64,
    x3: &mut u64,
    y0: u64,
    y1: u64,
    y2: u64,
    y3: u64,
) {
    let mut w0 = y0.wrapping_add(y0.rotate_right(PREFOLD_ROT));
    let mut w1 = y1.wrapping_add(y1.rotate_right(PREFOLD_ROT));
    let mut w2 = y2.wrapping_add(y2.rotate_right(PREFOLD_ROT));
    let mut w3 = y3.wrapping_add(y3.rotate_right(PREFOLD_ROT));

    w0 = w0.wrapping_add(w0 >> CT_MR2_V4_ADD_SHR);
    w1 = w1.wrapping_add(w1 >> CT_MR2_V4_ADD_SHR);
    w2 = w2.wrapping_add(w2 >> CT_MR2_V4_ADD_SHR);
    w3 = w3.wrapping_add(w3 >> CT_MR2_V4_ADD_SHR);

    w0 ^= w0 >> CT_MR2_V4_XOR_SHR;
    w1 ^= w1 >> CT_MR2_V4_XOR_SHR;
    w2 ^= w2 >> CT_MR2_V4_XOR_SHR;
    w3 ^= w3 >> CT_MR2_V4_XOR_SHR;

    w0 ^= w0 << 32;
    w1 ^= w1 << 32;
    w2 ^= w2 << 32;
    w3 ^= w3 << 32;

    w0 ^= w0 << 16;
    w1 ^= w1 << 16;
    w2 ^= w2 << 16;
    w3 ^= w3 << 16;

    w0 ^= w0 << 8;
    w1 ^= w1 << 8;
    w2 ^= w2 << 8;
    w3 ^= w3 << 8;

    w0 ^= w0 << 4;
    w1 ^= w1 << 4;
    w2 ^= w2 << 4;
    w3 ^= w3 << 4;

    w0 ^= w0 << 2;
    w1 ^= w1 << 2;
    w2 ^= w2 << 2;
    w3 ^= w3 << 2;

    let mut a0 = x0.rotate_right(MORPH_BASE_ROT);
    let mut a1 = x1.rotate_right(MORPH_BASE_ROT);
    let mut a2 = x2.rotate_right(MORPH_BASE_ROT);
    let mut a3 = x3.rotate_right(MORPH_BASE_ROT);

    let m0_0 = black_box(((w0 as i64) >> 63) as u64);
    let m0_1 = black_box(((w1 as i64) >> 63) as u64);
    let m0_2 = black_box(((w2 as i64) >> 63) as u64);
    let m0_3 = black_box(((w3 as i64) >> 63) as u64);

    a0 ^= (a0 ^ a0.rotate_right(MORPH_STRIDE_0)) & m0_0;
    a1 ^= (a1 ^ a1.rotate_right(MORPH_STRIDE_0)) & m0_1;
    a2 ^= (a2 ^ a2.rotate_right(MORPH_STRIDE_0)) & m0_2;
    a3 ^= (a3 ^ a3.rotate_right(MORPH_STRIDE_0)) & m0_3;

    let m1_0 = black_box((((w0 << 1) as i64) >> 63) as u64);
    let m1_1 = black_box((((w1 << 1) as i64) >> 63) as u64);
    let m1_2 = black_box((((w2 << 1) as i64) >> 63) as u64);
    let m1_3 = black_box((((w3 << 1) as i64) >> 63) as u64);

    a0 ^= (a0 ^ a0.rotate_right(MORPH_STRIDE_1)) & m1_0;
    a1 ^= (a1 ^ a1.rotate_right(MORPH_STRIDE_1)) & m1_1;
    a2 ^= (a2 ^ a2.rotate_right(MORPH_STRIDE_1)) & m1_2;
    a3 ^= (a3 ^ a3.rotate_right(MORPH_STRIDE_1)) & m1_3;

    *x0 = a0;
    *x1 = a1;
    *x2 = a2;
    *x3 = a3;
}

/// True 3-scratch in-place Split-Chi ($\chi_{5,3}$).
#[inline(always)]
fn chi_5_3_inplace(s: &mut [u64; 8]) {
    let mut t0 = s[0];
    let mut t1 = s[1];

    let mut t2 = (!s[1]) & s[2];
    s[0] ^= t2;
    t2 = (!s[2]) & s[3];
    s[1] ^= t2;
    t2 = (!s[3]) & s[4];
    s[2] ^= t2;
    t2 = (!s[4]) & t0;
    s[3] ^= t2;
    t2 = (!t0) & t1;
    s[4] ^= t2;

    t0 = s[5];
    t1 = s[6];
    t2 = (!s[6]) & s[7];
    s[5] ^= t2;
    t2 = (!s[7]) & t0;
    s[6] ^= t2;
    t2 = (!t0) & t1;
    s[7] ^= t2;
}

/// Non-Affine Pair-Breaking Lane Permutation ($\pi_{v3} = (5, 6, 7, 0, 2, 1, 4, 3)$).
#[inline(always)]
fn pi_v3(s: &mut [u64; 8]) {
    let orig = *s;
    s[5] = orig[0];
    s[6] = orig[1];
    s[7] = orig[2];
    s[0] = orig[3];
    s[2] = orig[4];
    s[1] = orig[5];
    s[4] = orig[6];
    s[3] = orig[7];
}

/// Full Double-Rotate ARX ($\mathcal{A}_{v3}$).
#[inline(always)]
fn arx_mix_v3(s: &mut [u64; 8]) {
    let t0 = s[0].wrapping_add(s[4]);
    s[0] = t0.rotate_left(ARX_SIGMA[0]);
    s[4] = s[4].rotate_right(ARX_RHO[0]) ^ t0;

    let t1 = s[1].wrapping_add(s[5]);
    s[1] = t1.rotate_left(ARX_SIGMA[1]);
    s[5] = s[5].rotate_right(ARX_RHO[1]) ^ t1;

    let t2 = s[2].wrapping_add(s[6]);
    s[2] = t2.rotate_left(ARX_SIGMA[2]);
    s[6] = s[6].rotate_right(ARX_RHO[2]) ^ t2;

    let t3 = s[3].wrapping_add(s[7]);
    s[3] = t3.rotate_left(ARX_SIGMA[3]);
    s[7] = s[7].rotate_right(ARX_RHO[3]) ^ t3;
}

#[inline(always)]
fn round_even<const R: usize>(s: &mut [u64; 8]) {
    let rc = RC[R];
    s[0] ^= rc;
    s[4] ^= rc.rotate_right(32);

    arx_mix_v3(s);

    let (y0, y1, y2, y3) = (s[5], s[6], s[7], s[4]);
    let [r0, r1, r2, r3, c0, c1, c2, c3] = s;
    ct_mr2_v4_quad(r0, r1, r2, r3, y0, y1, y2, y3);

    let (u0, u1, u2, u3) = (*r3, *r0, *r1, *r2);
    ct_mr2_v4_quad(c0, c1, c2, c3, u0, u1, u2, u3);

    chi_5_3_inplace(s);
    pi_v3(s);
}

#[inline(always)]
fn round_odd<const R: usize>(s: &mut [u64; 8]) {
    let rc = RC[R];
    s[0] ^= rc;
    s[4] ^= rc.rotate_right(32);

    arx_mix_v3(s);
    chi_5_3_inplace(s);
    pi_v3(s);
}

macro_rules! permute_16_body_scalar {
    ($s:expr) => {{
        let __s: &mut [u64; 8] = $s;
        round_even::<0>(__s);
        round_odd::<1>(__s);
        round_even::<2>(__s);
        round_odd::<3>(__s);
        round_even::<4>(__s);
        round_odd::<5>(__s);
        round_even::<6>(__s);
        round_odd::<7>(__s);
        round_even::<8>(__s);
        round_odd::<9>(__s);
        round_even::<10>(__s);
        round_odd::<11>(__s);
        round_even::<12>(__s);
        round_odd::<13>(__s);
        round_even::<14>(__s);
        round_odd::<15>(__s);
    }};
}

macro_rules! permute_20_body_scalar {
    ($s:expr) => {{
        let __s: &mut [u64; 8] = $s;
        permute_16_body_scalar!(__s);
        round_even::<16>(__s);
        round_odd::<17>(__s);
        round_even::<18>(__s);
        round_odd::<19>(__s);
    }};
}

macro_rules! permute_32_body_scalar {
    ($s:expr) => {{
        let __s: &mut [u64; 8] = $s;
        permute_20_body_scalar!(__s);
        round_even::<20>(__s);
        round_odd::<21>(__s);
        round_even::<22>(__s);
        round_odd::<23>(__s);
        round_even::<24>(__s);
        round_odd::<25>(__s);
        round_even::<26>(__s);
        round_odd::<27>(__s);
        round_even::<28>(__s);
        round_odd::<29>(__s);
        round_even::<30>(__s);
        round_odd::<31>(__s);
    }};
}

/// 16-round data permutation ($P_{16}$, compiled once for fast builds & zero branch/call body).
#[inline(never)]
pub fn permute_16(state: &mut MorphicState) {
    permute_16_body_scalar!(&mut state.lanes);
}

/// 20-round full permutation ($P_{20}$, compiled once for fast builds & zero branch/call body).
#[inline(never)]
pub fn permute_20(state: &mut MorphicState) {
    permute_20_body_scalar!(&mut state.lanes);
}

/// 32-round sovereign permutation ($P_{32}$, compiled once for fast builds & zero branch/call body).
#[inline(never)]
pub fn permute_32(state: &mut MorphicState) {
    permute_32_body_scalar!(&mut state.lanes);
}

#[inline(always)]
pub fn permute_rounds(state: &mut MorphicState, rounds: usize) {
    match rounds {
        16 => permute_16(state),
        20 => permute_20(state),
        _ => permute_32(state),
    }
}

/// Executes a single round `r` (`0..32`), used for reduced-round avalanche verification.
pub fn permute_single_round(state: &mut MorphicState, r: usize) {
    let s = &mut state.lanes;
    match r {
        0 => round_even::<0>(s),
        1 => round_odd::<1>(s),
        2 => round_even::<2>(s),
        3 => round_odd::<3>(s),
        4 => round_even::<4>(s),
        5 => round_odd::<5>(s),
        6 => round_even::<6>(s),
        7 => round_odd::<7>(s),
        8 => round_even::<8>(s),
        9 => round_odd::<9>(s),
        10 => round_even::<10>(s),
        11 => round_odd::<11>(s),
        12 => round_even::<12>(s),
        13 => round_odd::<13>(s),
        14 => round_even::<14>(s),
        15 => round_odd::<15>(s),
        16 => round_even::<16>(s),
        17 => round_odd::<17>(s),
        18 => round_even::<18>(s),
        19 => round_odd::<19>(s),
        20 => round_even::<20>(s),
        21 => round_odd::<21>(s),
        22 => round_even::<22>(s),
        23 => round_odd::<23>(s),
        24 => round_even::<24>(s),
        25 => round_odd::<25>(s),
        26 => round_even::<26>(s),
        27 => round_odd::<27>(s),
        28 => round_even::<28>(s),
        29 => round_odd::<29>(s),
        30 => round_even::<30>(s),
        31 => round_odd::<31>(s),
        _ => {}
    }
}

pub fn permute_4way_rounds(soa: &mut SoaState4, rounds: usize) {
    for c in 0..4 {
        let mut st = MorphicState::new([
            soa.lanes[0][c],
            soa.lanes[1][c],
            soa.lanes[2][c],
            soa.lanes[3][c],
            soa.lanes[4][c],
            soa.lanes[5][c],
            soa.lanes[6][c],
            soa.lanes[7][c],
        ]);
        permute_rounds(&mut st, rounds);
        for l in 0..8 {
            soa.lanes[l][c] = st.lanes[l];
        }
    }
}

pub fn permute_16_4way(soa: &mut SoaState4) {
    permute_4way_rounds(soa, 16);
}

pub fn permute_20_4way(soa: &mut SoaState4) {
    permute_4way_rounds(soa, 20);
}

pub fn permute_32_4way(soa: &mut SoaState4) {
    permute_4way_rounds(soa, 32);
}

/// Exported zero-drift scalar $P_{16}$ audit symbol (expands `permute_16_body_scalar!` directly).
#[cfg(feature = "audit")]
#[no_mangle]
#[inline(never)]
pub extern "C" fn nibblx512_audit_scalar_permute_16(st: &mut MorphicState) {
    permute_16_body_scalar!(&mut st.lanes);
}

/// Exported zero-drift scalar $P_{20}$ audit symbol (expands `permute_20_body_scalar!` directly).
#[cfg(feature = "audit")]
#[no_mangle]
#[inline(never)]
pub extern "C" fn nibblx512_audit_scalar_permute_20(st: &mut MorphicState) {
    permute_20_body_scalar!(&mut st.lanes);
}

/// Exported zero-drift scalar $P_{32}$ audit symbol (expands `permute_32_body_scalar!` directly).
#[cfg(feature = "audit")]
#[no_mangle]
#[inline(never)]
pub extern "C" fn nibblx512_audit_scalar_permute_32(st: &mut MorphicState) {
    permute_32_body_scalar!(&mut st.lanes);
}
