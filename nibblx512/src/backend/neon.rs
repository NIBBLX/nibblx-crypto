//! ARM64 NEON 4-Way (2 x 128-bit) v4.0.0 ("Sovereign") parallel permutation & fused 2-Pass SIV 64 KB kernels.
//!
//! Implements `CT-MR2_v4` (`W0 = Y + ROR(Y, 17); W1 = W0 + (W0 >> 1); W2 = W1 ^ (W1 >> 11)` +
//! 5-step SHL-fold + MSB-only `vcltq_s64`), $P_{16}$ / $P_{20}$ / $P_{32}$ shared macros
//! with zero `bl`/`blr` instructions and zero audit drift.

#![cfg(target_arch = "aarch64")]

use core::arch::aarch64::{
    int64x2_t, uint64x2_t, vaddq_u64, vandq_u64, vbicq_u64, vcltq_s64, vdupq_n_s64, vdupq_n_u64,
    veorq_u64, vld1q_u64, vreinterpretq_s64_u64, vshlq_n_u64, vshrq_n_u64, vsriq_n_u64, vst1q_u64,
    vtrn1q_u64, vtrn2q_u64,
};
use core::hint::black_box;

use crate::constants::{CASE_FULL, RC};
use crate::state::SoaState4;
use crate::{CHUNK_SIZE, RATE_BYTES};

macro_rules! ror64_x2 {
    ($x:expr, $r:literal, $l:literal) => {
        vsriq_n_u64::<$r>(vshlq_n_u64::<$l>($x), $x)
    };
}

macro_rules! rol64_x2 {
    ($x:expr, $l:literal, $r:literal) => {
        vsriq_n_u64::<$r>(vshlq_n_u64::<$l>($x), $x)
    };
}

macro_rules! ct_mr2_v4_quad_x2 {
    ($x0:expr, $x1:expr, $x2:expr, $x3:expr, $y0:expr, $y1:expr, $y2:expr, $y3:expr, $zero_s:expr) => {{
        // PF1 non-linear pre-fold: W0 = Y + ROR(Y, 17)
        let mut w0 = vaddq_u64($y0, ror64_x2!($y0, 17, 47));
        let mut w1 = vaddq_u64($y1, ror64_x2!($y1, 17, 47));
        let mut w2 = vaddq_u64($y2, ror64_x2!($y2, 17, 47));
        let mut w3 = vaddq_u64($y3, ror64_x2!($y3, 17, 47));

        // CT-MR2_v4 asymmetric odd-shift mix: W1 = W0 + (W0 >> 1); W2 = W1 ^ (W1 >> 11)
        w0 = vaddq_u64(w0, vshrq_n_u64::<1>(w0));
        w1 = vaddq_u64(w1, vshrq_n_u64::<1>(w1));
        w2 = vaddq_u64(w2, vshrq_n_u64::<1>(w2));
        w3 = vaddq_u64(w3, vshrq_n_u64::<1>(w3));

        w0 = veorq_u64(w0, vshrq_n_u64::<11>(w0));
        w1 = veorq_u64(w1, vshrq_n_u64::<11>(w1));
        w2 = veorq_u64(w2, vshrq_n_u64::<11>(w2));
        w3 = veorq_u64(w3, vshrq_n_u64::<11>(w3));

        // 5-step interleaved SHL-fold (32, 16, 8, 4, 2)
        w0 = veorq_u64(w0, vshlq_n_u64::<32>(w0));
        w1 = veorq_u64(w1, vshlq_n_u64::<32>(w1));
        w2 = veorq_u64(w2, vshlq_n_u64::<32>(w2));
        w3 = veorq_u64(w3, vshlq_n_u64::<32>(w3));

        w0 = veorq_u64(w0, vshlq_n_u64::<16>(w0));
        w1 = veorq_u64(w1, vshlq_n_u64::<16>(w1));
        w2 = veorq_u64(w2, vshlq_n_u64::<16>(w2));
        w3 = veorq_u64(w3, vshlq_n_u64::<16>(w3));

        w0 = veorq_u64(w0, vshlq_n_u64::<8>(w0));
        w1 = veorq_u64(w1, vshlq_n_u64::<8>(w1));
        w2 = veorq_u64(w2, vshlq_n_u64::<8>(w2));
        w3 = veorq_u64(w3, vshlq_n_u64::<8>(w3));

        w0 = veorq_u64(w0, vshlq_n_u64::<4>(w0));
        w1 = veorq_u64(w1, vshlq_n_u64::<4>(w1));
        w2 = veorq_u64(w2, vshlq_n_u64::<4>(w2));
        w3 = veorq_u64(w3, vshlq_n_u64::<4>(w3));

        w0 = veorq_u64(w0, vshlq_n_u64::<2>(w0));
        w1 = veorq_u64(w1, vshlq_n_u64::<2>(w1));
        w2 = veorq_u64(w2, vshlq_n_u64::<2>(w2));
        w3 = veorq_u64(w3, vshlq_n_u64::<2>(w3));

        macro_rules! apply_morph_x2 {
            ($dst:expr, $w:expr) => {{
                let mut a = ror64_x2!($dst, 11, 53);
                let m0 = vcltq_s64(vreinterpretq_s64_u64($w), $zero_s);
                let m1 = vcltq_s64(vreinterpretq_s64_u64(vshlq_n_u64::<1>($w)), $zero_s);
                let d0 = veorq_u64(a, ror64_x2!(a, 17, 47));
                a = veorq_u64(a, vandq_u64(d0, m0));
                let d1 = veorq_u64(a, ror64_x2!(a, 31, 33));
                $dst = veorq_u64(a, vandq_u64(d1, m1));
            }};
        }

        apply_morph_x2!($x0, w0);
        apply_morph_x2!($x1, w1);
        apply_morph_x2!($x2, w2);
        apply_morph_x2!($x3, w3);
    }};
}

macro_rules! arx_mix_v3_x2 {
    ($v:expr) => {{
        let t0 = vaddq_u64($v[0], $v[4]);
        $v[0] = rol64_x2!(t0, 7, 57);
        $v[4] = veorq_u64(ror64_x2!($v[4], 19, 45), t0);

        let t1 = vaddq_u64($v[1], $v[5]);
        $v[1] = rol64_x2!(t1, 13, 51);
        $v[5] = veorq_u64(ror64_x2!($v[5], 27, 37), t1);

        let t2 = vaddq_u64($v[2], $v[6]);
        $v[2] = rol64_x2!(t2, 29, 35);
        $v[6] = veorq_u64(ror64_x2!($v[6], 41, 23), t2);

        let t3 = vaddq_u64($v[3], $v[7]);
        $v[3] = rol64_x2!(t3, 43, 21);
        $v[7] = veorq_u64(ror64_x2!($v[7], 53, 11), t3);
    }};
}

macro_rules! chi_and_pi_x2 {
    ($v:expr) => {{
        let mut c0 = $v[0];
        let mut c1 = $v[1];
        $v[0] = veorq_u64($v[0], vbicq_u64($v[2], $v[1]));
        $v[1] = veorq_u64($v[1], vbicq_u64($v[3], $v[2]));
        $v[2] = veorq_u64($v[2], vbicq_u64($v[4], $v[3]));
        $v[3] = veorq_u64($v[3], vbicq_u64(c0, $v[4]));
        $v[4] = veorq_u64($v[4], vbicq_u64(c1, c0));

        c0 = $v[5];
        c1 = $v[6];
        $v[5] = veorq_u64($v[5], vbicq_u64($v[7], $v[6]));
        $v[6] = veorq_u64($v[6], vbicq_u64(c0, $v[7]));
        $v[7] = veorq_u64($v[7], vbicq_u64(c1, c0));

        let orig = *$v;
        $v[5] = orig[0];
        $v[6] = orig[1];
        $v[7] = orig[2];
        $v[0] = orig[3];
        $v[2] = orig[4];
        $v[1] = orig[5];
        $v[4] = orig[6];
        $v[3] = orig[7];
    }};
}

macro_rules! round_even_x2 {
    ($v:expr, $zero_s:expr, $r:expr) => {{
        let rc = RC[$r];
        $v[0] = veorq_u64($v[0], vdupq_n_u64(rc));
        $v[4] = veorq_u64($v[4], vdupq_n_u64(rc.rotate_right(32)));
        arx_mix_v3_x2!($v);
        let (y0, y1, y2, y3) = ($v[5], $v[6], $v[7], $v[4]);
        ct_mr2_v4_quad_x2!($v[0], $v[1], $v[2], $v[3], y0, y1, y2, y3, $zero_s);
        let (u0, u1, u2, u3) = ($v[3], $v[0], $v[1], $v[2]);
        ct_mr2_v4_quad_x2!($v[4], $v[5], $v[6], $v[7], u0, u1, u2, u3, $zero_s);
        chi_and_pi_x2!($v);
    }};
}

macro_rules! round_odd_x2 {
    ($v:expr, $r:expr) => {{
        let rc = RC[$r];
        $v[0] = veorq_u64($v[0], vdupq_n_u64(rc));
        $v[4] = veorq_u64($v[4], vdupq_n_u64(rc.rotate_right(32)));
        arx_mix_v3_x2!($v);
        chi_and_pi_x2!($v);
    }};
}

/// Single Source of Truth for unrolled ARM64 NEON $P_{16}$ body (shared by production & audit).
macro_rules! permute_16_body_x2 {
    ($v:expr, $zero_s:expr) => {{
        let __v: &mut [uint64x2_t; 8] = $v;
        let __z: int64x2_t = $zero_s;
        round_even_x2!(__v, __z, 0);
        round_odd_x2!(__v, 1);
        round_even_x2!(__v, __z, 2);
        round_odd_x2!(__v, 3);
        round_even_x2!(__v, __z, 4);
        round_odd_x2!(__v, 5);
        round_even_x2!(__v, __z, 6);
        round_odd_x2!(__v, 7);
        round_even_x2!(__v, __z, 8);
        round_odd_x2!(__v, 9);
        round_even_x2!(__v, __z, 10);
        round_odd_x2!(__v, 11);
        round_even_x2!(__v, __z, 12);
        round_odd_x2!(__v, 13);
        round_even_x2!(__v, __z, 14);
        round_odd_x2!(__v, 15);
    }};
}

/// Single Source of Truth for unrolled ARM64 NEON $P_{20}$ body (shared by production & audit).
macro_rules! permute_20_body_x2 {
    ($v:expr, $zero_s:expr) => {{
        let __v: &mut [uint64x2_t; 8] = $v;
        let __z: int64x2_t = $zero_s;
        permute_16_body_x2!(__v, __z);
        round_even_x2!(__v, __z, 16);
        round_odd_x2!(__v, 17);
        round_even_x2!(__v, __z, 18);
        round_odd_x2!(__v, 19);
    }};
}

/// Single Source of Truth for unrolled ARM64 NEON $P_{32}$ body (shared by production & audit).
macro_rules! permute_32_body_x2 {
    ($v:expr, $zero_s:expr) => {{
        let __v: &mut [uint64x2_t; 8] = $v;
        let __z: int64x2_t = $zero_s;
        permute_20_body_x2!(__v, __z);
        round_even_x2!(__v, __z, 20);
        round_odd_x2!(__v, 21);
        round_even_x2!(__v, __z, 22);
        round_odd_x2!(__v, 23);
        round_even_x2!(__v, __z, 24);
        round_odd_x2!(__v, 25);
        round_even_x2!(__v, __z, 26);
        round_odd_x2!(__v, 27);
        round_even_x2!(__v, __z, 28);
        round_odd_x2!(__v, 29);
        round_even_x2!(__v, __z, 30);
        round_odd_x2!(__v, 31);
    }};
}

#[target_feature(enable = "neon")]
#[inline(never)]
unsafe fn run_20_x2_outline(v: &mut [uint64x2_t; 8], zero_s: int64x2_t) {
    permute_20_body_x2!(v, zero_s);
}

#[target_feature(enable = "neon")]
#[inline(never)]
unsafe fn run_32_x2_outline(v: &mut [uint64x2_t; 8], zero_s: int64x2_t) {
    permute_32_body_x2!(v, zero_s);
}

#[target_feature(enable = "neon")]
#[inline(never)]
unsafe fn run_16_x2_outline(v: &mut [uint64x2_t; 8], zero_s: int64x2_t) {
    permute_16_body_x2!(v, zero_s);
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn run_x2<const ROUNDS: usize>(v: &mut [uint64x2_t; 8], zero_s: int64x2_t) {
    match ROUNDS {
        16 => unsafe { run_16_x2_outline(v, zero_s) },
        20 => unsafe { run_20_x2_outline(v, zero_s) },
        _ => unsafe { run_32_x2_outline(v, zero_s) },
    }
}

/// 4-way NEON permutation for `ROUNDS` in `{16, 20, 32}`.
///
/// # Safety
/// Caller must guarantee CPU supports `neon`.
#[target_feature(enable = "neon")]
pub unsafe fn permute_4way<const ROUNDS: usize>(soa: &mut SoaState4) {
    let zero_s = vdupq_n_s64(0);
    let zero_u = vdupq_n_u64(0);
    let mut lo = [zero_u; 8];
    let mut hi = [zero_u; 8];
    unsafe {
        for i in 0..8 {
            lo[i] = vld1q_u64(soa.lanes[i].as_ptr());
            hi[i] = vld1q_u64(soa.lanes[i].as_ptr().add(2));
        }
        run_x2::<ROUNDS>(&mut lo, zero_s);
        run_x2::<ROUNDS>(&mut hi, zero_s);
        for i in 0..8 {
            vst1q_u64(soa.lanes[i].as_mut_ptr(), lo[i]);
            vst1q_u64(soa.lanes[i].as_mut_ptr().add(2), hi[i]);
            lo[i] = zero_u;
            hi[i] = zero_u;
        }
    }
    black_box((lo, hi));
}

/// Fused 4-Way NEON SIV Pass 1 (MAC): absorbs 4 x 64 KB plaintext chunks into 4 x 256-bit SIV tags.
///
/// # Safety
/// Caller must guarantee CPU supports `neon` and every chunk has length `CHUNK_SIZE`.
#[target_feature(enable = "neon")]
pub unsafe fn siv_mac_4_full_chunks<const DATA_ROUNDS: usize, const INIT_ROUNDS: usize>(
    soa: &mut SoaState4,
    chunks: [&[u8]; 4],
    k: &[u64; 4],
    ad: &[u64; 4],
) {
    let zero_s = vdupq_n_s64(0);
    let zero_u = vdupq_n_u64(0);
    let mut kv = [
        vdupq_n_u64(k[0]),
        vdupq_n_u64(k[1]),
        vdupq_n_u64(k[2]),
        vdupq_n_u64(k[3]),
    ];
    let mut adv = [
        vdupq_n_u64(ad[0]),
        vdupq_n_u64(ad[1]),
        vdupq_n_u64(ad[2]),
        vdupq_n_u64(ad[3]),
    ];
    let full_blocks = CHUNK_SIZE / RATE_BYTES;

    for pair in 0..2 {
        let base = pair * 2;
        let mut v = [zero_u; 8];
        unsafe {
            for i in 0..8 {
                v[i] = vld1q_u64(soa.lanes[i].as_ptr().add(base));
            }
            run_x2::<INIT_ROUNDS>(&mut v, zero_s);
            for i in 0..4 {
                v[4 + i] = veorq_u64(v[4 + i], kv[i]);
                v[i] = veorq_u64(v[i], adv[i]);
            }
            run_x2::<DATA_ROUNDS>(&mut v, zero_s);

            let pa = chunks[base].as_ptr();
            let pb = chunks[base + 1].as_ptr();
            for b in 0..full_blocks {
                let off = b * RATE_BYTES;
                let a01 = vld1q_u64(pa.add(off) as *const u64);
                let b01 = vld1q_u64(pb.add(off) as *const u64);
                let a23 = vld1q_u64(pa.add(off + 16) as *const u64);
                let b23 = vld1q_u64(pb.add(off + 16) as *const u64);

                v[0] = veorq_u64(v[0], vtrn1q_u64(a01, b01));
                v[1] = veorq_u64(v[1], vtrn2q_u64(a01, b01));
                v[2] = veorq_u64(v[2], vtrn1q_u64(a23, b23));
                v[3] = veorq_u64(v[3], vtrn2q_u64(a23, b23));

                if b + 1 < full_blocks {
                    run_x2::<DATA_ROUNDS>(&mut v, zero_s);
                }
            }

            v[6] = veorq_u64(v[6], vdupq_n_u64(CHUNK_SIZE as u64));
            v[7] = veorq_u64(v[7], vdupq_n_u64(CASE_FULL));
            for i in 0..4 {
                v[4 + i] = veorq_u64(v[4 + i], kv[i]);
            }
            run_x2::<INIT_ROUNDS>(&mut v, zero_s);

            for i in 0..4 {
                vst1q_u64(soa.lanes[i].as_mut_ptr().add(base), veorq_u64(v[i], kv[i]));
            }
            for i in 0..8 {
                v[i] = zero_u;
            }
        }
        black_box(v);
    }
    for i in 0..4 {
        kv[i] = zero_u;
        adv[i] = zero_u;
    }
    black_box((kv, adv));
}

/// Fused 4-Way NEON SIV Pass 2 (CTR): encrypts or decrypts 4 x 64 KB chunks from 4 x 256-bit SIV tags.
///
/// # Safety
/// Caller must guarantee CPU supports `neon` and every chunk has length `CHUNK_SIZE`.
#[target_feature(enable = "neon")]
pub unsafe fn siv_ctr_4_full_chunks<const DATA_ROUNDS: usize, const INIT_ROUNDS: usize>(
    soa: &mut SoaState4,
    chunks: [&mut [u8]; 4],
    k: &[u64; 4],
    siv_tags: &[[u64; 4]; 4],
) {
    let zero_s = vdupq_n_s64(0);
    let zero_u = vdupq_n_u64(0);
    let mut kv = [
        vdupq_n_u64(k[0]),
        vdupq_n_u64(k[1]),
        vdupq_n_u64(k[2]),
        vdupq_n_u64(k[3]),
    ];
    let full_blocks = CHUNK_SIZE / RATE_BYTES;

    let ptrs = [
        chunks[0].as_mut_ptr(),
        chunks[1].as_mut_ptr(),
        chunks[2].as_mut_ptr(),
        chunks[3].as_mut_ptr(),
    ];

    for pair in 0..2 {
        let base = pair * 2;
        let mut v = [zero_u; 8];
        unsafe {
            for i in 0..8 {
                v[i] = vld1q_u64(soa.lanes[i].as_ptr().add(base));
            }
            run_x2::<INIT_ROUNDS>(&mut v, zero_s);
            for i in 0..4 {
                v[4 + i] = veorq_u64(v[4 + i], kv[i]);
            }

            let ta01 = vld1q_u64(siv_tags[base].as_ptr());
            let tb01 = vld1q_u64(siv_tags[base + 1].as_ptr());
            let ta23 = vld1q_u64(siv_tags[base].as_ptr().add(2));
            let tb23 = vld1q_u64(siv_tags[base + 1].as_ptr().add(2));
            v[0] = veorq_u64(v[0], vtrn1q_u64(ta01, tb01));
            v[1] = veorq_u64(v[1], vtrn2q_u64(ta01, tb01));
            v[2] = veorq_u64(v[2], vtrn1q_u64(ta23, tb23));
            v[3] = veorq_u64(v[3], vtrn2q_u64(ta23, tb23));
            run_x2::<INIT_ROUNDS>(&mut v, zero_s);

            let pa = ptrs[base];
            let pb = ptrs[base + 1];
            for b in 0..full_blocks {
                let off = b * RATE_BYTES;
                let a01 = vld1q_u64(pa.add(off) as *const u64);
                let b01 = vld1q_u64(pb.add(off) as *const u64);
                let a23 = vld1q_u64(pa.add(off + 16) as *const u64);
                let b23 = vld1q_u64(pb.add(off + 16) as *const u64);

                let w0 = veorq_u64(vtrn1q_u64(a01, b01), v[0]);
                let w1 = veorq_u64(vtrn2q_u64(a01, b01), v[1]);
                let w2 = veorq_u64(vtrn1q_u64(a23, b23), v[2]);
                let w3 = veorq_u64(vtrn2q_u64(a23, b23), v[3]);

                vst1q_u64(pa.add(off) as *mut u64, vtrn1q_u64(w0, w1));
                vst1q_u64(pb.add(off) as *mut u64, vtrn2q_u64(w0, w1));
                vst1q_u64(pa.add(off + 16) as *mut u64, vtrn1q_u64(w2, w3));
                vst1q_u64(pb.add(off + 16) as *mut u64, vtrn2q_u64(w2, w3));

                if b + 1 < full_blocks {
                    run_x2::<DATA_ROUNDS>(&mut v, zero_s);
                }
            }

            for i in 0..8 {
                v[i] = zero_u;
            }
        }
        black_box(v);
    }
    for i in 0..4 {
        kv[i] = zero_u;
    }
    black_box(kv);
}

/// Exported zero-drift ARM64 NEON $P_{16}$ audit symbol (expands `permute_16_body_x2!`).
///
/// # Safety
/// Caller must pass a valid pointer to `[uint64x2_t; 8]` on an ARM64 NEON CPU.
#[cfg(feature = "audit")]
#[no_mangle]
#[inline(never)]
#[target_feature(enable = "neon")]
pub unsafe extern "C" fn nibblx512_audit_neon_permute_16_inreg(v: &mut [uint64x2_t; 8]) {
    let zero_s = vdupq_n_s64(0);
    permute_16_body_x2!(v, zero_s);
}

/// Exported zero-drift ARM64 NEON $P_{20}$ audit symbol (expands `permute_20_body_x2!`).
///
/// # Safety
/// Caller must pass a valid pointer to `[uint64x2_t; 8]` on an ARM64 NEON CPU.
#[cfg(feature = "audit")]
#[no_mangle]
#[inline(never)]
#[target_feature(enable = "neon")]
pub unsafe extern "C" fn nibblx512_audit_neon_permute_20_inreg(v: &mut [uint64x2_t; 8]) {
    let zero_s = vdupq_n_s64(0);
    permute_20_body_x2!(v, zero_s);
}

/// Exported zero-drift ARM64 NEON $P_{32}$ audit symbol (expands `permute_32_body_x2!`).
///
/// # Safety
/// Caller must pass a valid pointer to `[uint64x2_t; 8]` on an ARM64 NEON CPU.
#[cfg(feature = "audit")]
#[no_mangle]
#[inline(never)]
#[target_feature(enable = "neon")]
pub unsafe extern "C" fn nibblx512_audit_neon_permute_32_inreg(v: &mut [uint64x2_t; 8]) {
    let zero_s = vdupq_n_s64(0);
    permute_32_body_x2!(v, zero_s);
}
