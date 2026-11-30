//! x86-64 AVX2 4-Way SoA v4.0.0 ("Sovereign") parallel permutation & fused 2-Pass SIV 64 KB kernels.
//!
//! Implements `CT-MR2_v4` (`W0 = Y + ROR(Y, 17); W1 = W0 + (W0 >> 1); W2 = W1 ^ (W1 >> 11)` +
//! 5-step SHL-fold + MSB-only `_mm256_cmpgt_epi64`), $P_{16}$ / $P_{20}$ / $P_{32}$ shared macros
//! with zero `call` instructions and zero audit drift.

#![cfg(target_arch = "x86_64")]

use core::arch::x86_64::{
    __m256i, _mm256_add_epi64, _mm256_and_si256, _mm256_andnot_si256, _mm256_cmpgt_epi64,
    _mm256_loadu_si256, _mm256_or_si256, _mm256_permute2x128_si256, _mm256_set1_epi64x,
    _mm256_setzero_si256, _mm256_slli_epi64, _mm256_srli_epi64, _mm256_storeu_si256,
    _mm256_unpackhi_epi64, _mm256_unpacklo_epi64, _mm256_xor_si256,
};
use core::hint::black_box;

use crate::constants::{CASE_FULL, RC};
use crate::state::SoaState4;
use crate::{CHUNK_SIZE, RATE_BYTES};

macro_rules! ror64_x4 {
    ($x:expr, $r:literal, $l:literal) => {
        _mm256_or_si256(_mm256_srli_epi64::<$r>($x), _mm256_slli_epi64::<$l>($x))
    };
}

macro_rules! rol64_x4 {
    ($x:expr, $l:literal, $r:literal) => {
        _mm256_or_si256(_mm256_slli_epi64::<$l>($x), _mm256_srli_epi64::<$r>($x))
    };
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn transpose4x4_u64(a: &mut __m256i, b: &mut __m256i, c: &mut __m256i, d: &mut __m256i) {
    let t0 = _mm256_unpacklo_epi64(*a, *b);
    let t1 = _mm256_unpackhi_epi64(*a, *b);
    let t2 = _mm256_unpacklo_epi64(*c, *d);
    let t3 = _mm256_unpackhi_epi64(*c, *d);
    *a = _mm256_permute2x128_si256::<0x20>(t0, t2);
    *b = _mm256_permute2x128_si256::<0x20>(t1, t3);
    *c = _mm256_permute2x128_si256::<0x31>(t0, t2);
    *d = _mm256_permute2x128_si256::<0x31>(t1, t3);
}

macro_rules! ct_mr2_v4_quad_x4 {
    ($x0:expr, $x1:expr, $x2:expr, $x3:expr, $y0:expr, $y1:expr, $y2:expr, $y3:expr, $zero:expr) => {{
        // PF1 non-linear pre-fold: W0 = Y + ROR(Y, 17)
        let mut w0 = _mm256_add_epi64($y0, ror64_x4!($y0, 17, 47));
        let mut w1 = _mm256_add_epi64($y1, ror64_x4!($y1, 17, 47));
        let mut w2 = _mm256_add_epi64($y2, ror64_x4!($y2, 17, 47));
        let mut w3 = _mm256_add_epi64($y3, ror64_x4!($y3, 17, 47));

        // CT-MR2_v4 asymmetric odd-shift mix: W1 = W0 + (W0 >> 1); W2 = W1 ^ (W1 >> 11)
        w0 = _mm256_add_epi64(w0, _mm256_srli_epi64::<1>(w0));
        w1 = _mm256_add_epi64(w1, _mm256_srli_epi64::<1>(w1));
        w2 = _mm256_add_epi64(w2, _mm256_srli_epi64::<1>(w2));
        w3 = _mm256_add_epi64(w3, _mm256_srli_epi64::<1>(w3));

        w0 = _mm256_xor_si256(w0, _mm256_srli_epi64::<11>(w0));
        w1 = _mm256_xor_si256(w1, _mm256_srli_epi64::<11>(w1));
        w2 = _mm256_xor_si256(w2, _mm256_srli_epi64::<11>(w2));
        w3 = _mm256_xor_si256(w3, _mm256_srli_epi64::<11>(w3));

        // 5-step interleaved SHL-fold (32, 16, 8, 4, 2)
        w0 = _mm256_xor_si256(w0, _mm256_slli_epi64::<32>(w0));
        w1 = _mm256_xor_si256(w1, _mm256_slli_epi64::<32>(w1));
        w2 = _mm256_xor_si256(w2, _mm256_slli_epi64::<32>(w2));
        w3 = _mm256_xor_si256(w3, _mm256_slli_epi64::<32>(w3));

        w0 = _mm256_xor_si256(w0, _mm256_slli_epi64::<16>(w0));
        w1 = _mm256_xor_si256(w1, _mm256_slli_epi64::<16>(w1));
        w2 = _mm256_xor_si256(w2, _mm256_slli_epi64::<16>(w2));
        w3 = _mm256_xor_si256(w3, _mm256_slli_epi64::<16>(w3));

        w0 = _mm256_xor_si256(w0, _mm256_slli_epi64::<8>(w0));
        w1 = _mm256_xor_si256(w1, _mm256_slli_epi64::<8>(w1));
        w2 = _mm256_xor_si256(w2, _mm256_slli_epi64::<8>(w2));
        w3 = _mm256_xor_si256(w3, _mm256_slli_epi64::<8>(w3));

        w0 = _mm256_xor_si256(w0, _mm256_slli_epi64::<4>(w0));
        w1 = _mm256_xor_si256(w1, _mm256_slli_epi64::<4>(w1));
        w2 = _mm256_xor_si256(w2, _mm256_slli_epi64::<4>(w2));
        w3 = _mm256_xor_si256(w3, _mm256_slli_epi64::<4>(w3));

        w0 = _mm256_xor_si256(w0, _mm256_slli_epi64::<2>(w0));
        w1 = _mm256_xor_si256(w1, _mm256_slli_epi64::<2>(w1));
        w2 = _mm256_xor_si256(w2, _mm256_slli_epi64::<2>(w2));
        w3 = _mm256_xor_si256(w3, _mm256_slli_epi64::<2>(w3));

        macro_rules! apply_morph_x4 {
            ($dst:expr, $w:expr) => {{
                let mut a = ror64_x4!($dst, 11, 53);
                let m0 = _mm256_cmpgt_epi64($zero, $w);
                let m1 = _mm256_cmpgt_epi64($zero, _mm256_slli_epi64::<1>($w));
                let d0 = _mm256_xor_si256(a, ror64_x4!(a, 17, 47));
                a = _mm256_xor_si256(a, _mm256_and_si256(d0, m0));
                let d1 = _mm256_xor_si256(a, ror64_x4!(a, 31, 33));
                $dst = _mm256_xor_si256(a, _mm256_and_si256(d1, m1));
            }};
        }

        apply_morph_x4!($x0, w0);
        apply_morph_x4!($x1, w1);
        apply_morph_x4!($x2, w2);
        apply_morph_x4!($x3, w3);
    }};
}

macro_rules! arx_chi_pi_x4 {
    ($v:expr) => {{
        let t0 = _mm256_add_epi64($v[0], $v[4]);
        $v[0] = rol64_x4!(t0, 7, 57);
        $v[4] = _mm256_xor_si256(ror64_x4!($v[4], 19, 45), t0);

        let t1 = _mm256_add_epi64($v[1], $v[5]);
        $v[1] = rol64_x4!(t1, 13, 51);
        $v[5] = _mm256_xor_si256(ror64_x4!($v[5], 27, 37), t1);

        let t2 = _mm256_add_epi64($v[2], $v[6]);
        $v[2] = rol64_x4!(t2, 29, 35);
        $v[6] = _mm256_xor_si256(ror64_x4!($v[6], 41, 23), t2);

        let t3 = _mm256_add_epi64($v[3], $v[7]);
        $v[3] = rol64_x4!(t3, 43, 21);
        $v[7] = _mm256_xor_si256(ror64_x4!($v[7], 53, 11), t3);
    }};
}

macro_rules! chi_and_pi_x4 {
    ($v:expr) => {{
        let mut c0 = $v[0];
        let mut c1 = $v[1];
        $v[0] = _mm256_xor_si256($v[0], _mm256_andnot_si256($v[1], $v[2]));
        $v[1] = _mm256_xor_si256($v[1], _mm256_andnot_si256($v[2], $v[3]));
        $v[2] = _mm256_xor_si256($v[2], _mm256_andnot_si256($v[3], $v[4]));
        $v[3] = _mm256_xor_si256($v[3], _mm256_andnot_si256($v[4], c0));
        $v[4] = _mm256_xor_si256($v[4], _mm256_andnot_si256(c0, c1));

        c0 = $v[5];
        c1 = $v[6];
        $v[5] = _mm256_xor_si256($v[5], _mm256_andnot_si256($v[6], $v[7]));
        $v[6] = _mm256_xor_si256($v[6], _mm256_andnot_si256($v[7], c0));
        $v[7] = _mm256_xor_si256($v[7], _mm256_andnot_si256(c0, c1));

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

macro_rules! round_even_x4 {
    ($v:expr, $zero:expr, $r:expr) => {{
        let rc = RC[$r];
        $v[0] = _mm256_xor_si256($v[0], _mm256_set1_epi64x(rc as i64));
        $v[4] = _mm256_xor_si256($v[4], _mm256_set1_epi64x(rc.rotate_right(32) as i64));
        arx_chi_pi_x4!($v);
        let (y0, y1, y2, y3) = ($v[5], $v[6], $v[7], $v[4]);
        ct_mr2_v4_quad_x4!($v[0], $v[1], $v[2], $v[3], y0, y1, y2, y3, $zero);
        let (u0, u1, u2, u3) = ($v[3], $v[0], $v[1], $v[2]);
        ct_mr2_v4_quad_x4!($v[4], $v[5], $v[6], $v[7], u0, u1, u2, u3, $zero);
        chi_and_pi_x4!($v);
    }};
}

macro_rules! round_odd_x4 {
    ($v:expr, $r:expr) => {{
        let rc = RC[$r];
        $v[0] = _mm256_xor_si256($v[0], _mm256_set1_epi64x(rc as i64));
        $v[4] = _mm256_xor_si256($v[4], _mm256_set1_epi64x(rc.rotate_right(32) as i64));
        arx_chi_pi_x4!($v);
        chi_and_pi_x4!($v);
    }};
}

/// Single Source of Truth for unrolled AVX2 $P_{16}$ body (shared by production & audit symbol).
macro_rules! permute_16_body_x4 {
    ($v:expr, $zero:expr) => {{
        let __v: &mut [__m256i; 8] = $v;
        let __z: __m256i = $zero;
        round_even_x4!(__v, __z, 0);
        round_odd_x4!(__v, 1);
        round_even_x4!(__v, __z, 2);
        round_odd_x4!(__v, 3);
        round_even_x4!(__v, __z, 4);
        round_odd_x4!(__v, 5);
        round_even_x4!(__v, __z, 6);
        round_odd_x4!(__v, 7);
        round_even_x4!(__v, __z, 8);
        round_odd_x4!(__v, 9);
        round_even_x4!(__v, __z, 10);
        round_odd_x4!(__v, 11);
        round_even_x4!(__v, __z, 12);
        round_odd_x4!(__v, 13);
        round_even_x4!(__v, __z, 14);
        round_odd_x4!(__v, 15);
    }};
}

/// Single Source of Truth for unrolled AVX2 $P_{20}$ body (shared by production & audit symbol).
macro_rules! permute_20_body_x4 {
    ($v:expr, $zero:expr) => {{
        let __v: &mut [__m256i; 8] = $v;
        let __z: __m256i = $zero;
        permute_16_body_x4!(__v, __z);
        round_even_x4!(__v, __z, 16);
        round_odd_x4!(__v, 17);
        round_even_x4!(__v, __z, 18);
        round_odd_x4!(__v, 19);
    }};
}

/// Single Source of Truth for unrolled AVX2 $P_{32}$ body (shared by production & audit symbol).
macro_rules! permute_32_body_x4 {
    ($v:expr, $zero:expr) => {{
        let __v: &mut [__m256i; 8] = $v;
        let __z: __m256i = $zero;
        permute_20_body_x4!(__v, __z);
        round_even_x4!(__v, __z, 20);
        round_odd_x4!(__v, 21);
        round_even_x4!(__v, __z, 22);
        round_odd_x4!(__v, 23);
        round_even_x4!(__v, __z, 24);
        round_odd_x4!(__v, 25);
        round_even_x4!(__v, __z, 26);
        round_odd_x4!(__v, 27);
        round_even_x4!(__v, __z, 28);
        round_odd_x4!(__v, 29);
        round_even_x4!(__v, __z, 30);
        round_odd_x4!(__v, 31);
    }};
}

#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn permute_20_inreg_outline(v: &mut [__m256i; 8], zero: __m256i) {
    permute_20_body_x4!(v, zero);
}

#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn permute_32_inreg_outline(v: &mut [__m256i; 8], zero: __m256i) {
    permute_32_body_x4!(v, zero);
}

#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn permute_16_inreg_outline(v: &mut [__m256i; 8], zero: __m256i) {
    permute_16_body_x4!(v, zero);
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn permute_inreg<const ROUNDS: usize>(v: &mut [__m256i; 8], zero: __m256i) {
    match ROUNDS {
        16 => unsafe { permute_16_inreg_outline(v, zero) },
        20 => unsafe { permute_20_inreg_outline(v, zero) },
        _ => unsafe { permute_32_inreg_outline(v, zero) },
    }
}

/// 4-way AVX2 permutation for `ROUNDS` in `{16, 20, 32}`.
///
/// # Safety
/// Caller must guarantee CPU supports `avx2`.
#[target_feature(enable = "avx2")]
#[inline(never)]
pub unsafe fn permute_4way<const ROUNDS: usize>(soa: &mut SoaState4) {
    let zero = _mm256_setzero_si256();
    let mut v = [zero; 8];
    unsafe {
        for i in 0..8 {
            v[i] = _mm256_loadu_si256(soa.lanes[i].as_ptr() as *const __m256i);
        }
        permute_inreg::<ROUNDS>(&mut v, zero);
        for i in 0..8 {
            _mm256_storeu_si256(soa.lanes[i].as_mut_ptr() as *mut __m256i, v[i]);
            v[i] = zero;
        }
    }
    black_box(v);
    #[cfg(not(miri))]
    core::arch::x86_64::_mm256_zeroall();
}

/// Fused 4-Way AVX2 SIV Pass 1 (MAC): absorbs 4 x 64 KB plaintext chunks into 4 x 256-bit SIV tags.
///
/// # Safety
/// Caller must guarantee CPU supports `avx2` and every chunk has length `CHUNK_SIZE`.
#[target_feature(enable = "avx2")]
#[inline(never)]
pub unsafe fn siv_mac_4_full_chunks<const DATA_ROUNDS: usize, const INIT_ROUNDS: usize>(
    soa: &mut SoaState4,
    chunks: [&[u8]; 4],
    k: &[u64; 4],
    ad: &[u64; 4],
) {
    let zero = _mm256_setzero_si256();
    let mut v = [zero; 8];
    let mut kv = [
        _mm256_set1_epi64x(k[0] as i64),
        _mm256_set1_epi64x(k[1] as i64),
        _mm256_set1_epi64x(k[2] as i64),
        _mm256_set1_epi64x(k[3] as i64),
    ];
    let mut adv = [
        _mm256_set1_epi64x(ad[0] as i64),
        _mm256_set1_epi64x(ad[1] as i64),
        _mm256_set1_epi64x(ad[2] as i64),
        _mm256_set1_epi64x(ad[3] as i64),
    ];

    unsafe {
        for i in 0..8 {
            v[i] = _mm256_loadu_si256(soa.lanes[i].as_ptr() as *const __m256i);
        }
        permute_inreg::<INIT_ROUNDS>(&mut v, zero);
        for i in 0..4 {
            v[4 + i] = _mm256_xor_si256(v[4 + i], kv[i]);
            v[i] = _mm256_xor_si256(v[i], adv[i]);
        }
        permute_inreg::<DATA_ROUNDS>(&mut v, zero);

        let p0 = chunks[0].as_ptr();
        let p1 = chunks[1].as_ptr();
        let p2 = chunks[2].as_ptr();
        let p3 = chunks[3].as_ptr();
        let full_blocks = CHUNK_SIZE / RATE_BYTES;

        for b in 0..full_blocks {
            let off = b * RATE_BYTES;
            let mut w0 = _mm256_loadu_si256(p0.add(off) as *const __m256i);
            let mut w1 = _mm256_loadu_si256(p1.add(off) as *const __m256i);
            let mut w2 = _mm256_loadu_si256(p2.add(off) as *const __m256i);
            let mut w3 = _mm256_loadu_si256(p3.add(off) as *const __m256i);
            transpose4x4_u64(&mut w0, &mut w1, &mut w2, &mut w3);

            v[0] = _mm256_xor_si256(v[0], w0);
            v[1] = _mm256_xor_si256(v[1], w1);
            v[2] = _mm256_xor_si256(v[2], w2);
            v[3] = _mm256_xor_si256(v[3], w3);

            if b + 1 < full_blocks {
                permute_inreg::<DATA_ROUNDS>(&mut v, zero);
            }
        }

        v[6] = _mm256_xor_si256(v[6], _mm256_set1_epi64x(CHUNK_SIZE as i64));
        v[7] = _mm256_xor_si256(v[7], _mm256_set1_epi64x(CASE_FULL as i64));
        for i in 0..4 {
            v[4 + i] = _mm256_xor_si256(v[4 + i], kv[i]);
        }
        permute_inreg::<INIT_ROUNDS>(&mut v, zero);

        for i in 0..4 {
            let tag_lane = _mm256_xor_si256(v[i], kv[i]);
            _mm256_storeu_si256(soa.lanes[i].as_mut_ptr() as *mut __m256i, tag_lane);
        }
        for i in 0..8 {
            v[i] = zero;
        }
        for i in 0..4 {
            kv[i] = zero;
            adv[i] = zero;
        }
    }
    black_box((v, kv, adv));
    #[cfg(not(miri))]
    core::arch::x86_64::_mm256_zeroall();
}

/// Fused 4-Way AVX2 SIV Pass 2 (CTR): encrypts or decrypts 4 x 64 KB chunks from 4 x 256-bit SIV tags.
///
/// # Safety
/// Caller must guarantee CPU supports `avx2` and every chunk has length `CHUNK_SIZE`.
#[target_feature(enable = "avx2")]
#[inline(never)]
pub unsafe fn siv_ctr_4_full_chunks<const DATA_ROUNDS: usize, const INIT_ROUNDS: usize>(
    soa: &mut SoaState4,
    chunks: [&mut [u8]; 4],
    k: &[u64; 4],
    siv_tags: &[[u64; 4]; 4],
) {
    let zero = _mm256_setzero_si256();
    let mut v = [zero; 8];
    let mut kv = [
        _mm256_set1_epi64x(k[0] as i64),
        _mm256_set1_epi64x(k[1] as i64),
        _mm256_set1_epi64x(k[2] as i64),
        _mm256_set1_epi64x(k[3] as i64),
    ];

    unsafe {
        for i in 0..8 {
            v[i] = _mm256_loadu_si256(soa.lanes[i].as_ptr() as *const __m256i);
        }
        permute_inreg::<INIT_ROUNDS>(&mut v, zero);
        for i in 0..4 {
            v[4 + i] = _mm256_xor_si256(v[4 + i], kv[i]);
        }

        // Transpose the 4 per-chunk 256-bit SIV tags into lanes v[0..4]
        let mut t0 = _mm256_loadu_si256(siv_tags[0].as_ptr() as *const __m256i);
        let mut t1 = _mm256_loadu_si256(siv_tags[1].as_ptr() as *const __m256i);
        let mut t2 = _mm256_loadu_si256(siv_tags[2].as_ptr() as *const __m256i);
        let mut t3 = _mm256_loadu_si256(siv_tags[3].as_ptr() as *const __m256i);
        transpose4x4_u64(&mut t0, &mut t1, &mut t2, &mut t3);
        v[0] = _mm256_xor_si256(v[0], t0);
        v[1] = _mm256_xor_si256(v[1], t1);
        v[2] = _mm256_xor_si256(v[2], t2);
        v[3] = _mm256_xor_si256(v[3], t3);
        t0 = zero;
        t1 = zero;
        t2 = zero;
        t3 = zero;
        black_box((t0, t1, t2, t3));
        permute_inreg::<INIT_ROUNDS>(&mut v, zero);

        let p0 = chunks[0].as_mut_ptr();
        let p1 = chunks[1].as_mut_ptr();
        let p2 = chunks[2].as_mut_ptr();
        let p3 = chunks[3].as_mut_ptr();
        let full_blocks = CHUNK_SIZE / RATE_BYTES;

        for b in 0..full_blocks {
            let off = b * RATE_BYTES;
            let mut w0 = _mm256_loadu_si256(p0.add(off) as *const __m256i);
            let mut w1 = _mm256_loadu_si256(p1.add(off) as *const __m256i);
            let mut w2 = _mm256_loadu_si256(p2.add(off) as *const __m256i);
            let mut w3 = _mm256_loadu_si256(p3.add(off) as *const __m256i);
            transpose4x4_u64(&mut w0, &mut w1, &mut w2, &mut w3);

            w0 = _mm256_xor_si256(w0, v[0]);
            w1 = _mm256_xor_si256(w1, v[1]);
            w2 = _mm256_xor_si256(w2, v[2]);
            w3 = _mm256_xor_si256(w3, v[3]);

            transpose4x4_u64(&mut w0, &mut w1, &mut w2, &mut w3);
            _mm256_storeu_si256(p0.add(off) as *mut __m256i, w0);
            _mm256_storeu_si256(p1.add(off) as *mut __m256i, w1);
            _mm256_storeu_si256(p2.add(off) as *mut __m256i, w2);
            _mm256_storeu_si256(p3.add(off) as *mut __m256i, w3);

            if b + 1 < full_blocks {
                permute_inreg::<DATA_ROUNDS>(&mut v, zero);
            }
        }

        for i in 0..8 {
            v[i] = zero;
        }
        for i in 0..4 {
            kv[i] = zero;
        }
    }
    black_box((v, kv));
    #[cfg(not(miri))]
    core::arch::x86_64::_mm256_zeroall();
}

/// Exported zero-drift AVX2 $P_{16}$ audit symbol (expands `permute_16_body_x4!`).
///
/// # Safety
/// Caller must pass a valid pointer to `[__m256i; 8]` on an AVX2-capable CPU.
#[cfg(feature = "audit")]
#[no_mangle]
#[inline(never)]
#[target_feature(enable = "avx2")]
pub unsafe extern "C" fn nibblx512_audit_avx2_permute_16_inreg(v: &mut [__m256i; 8]) {
    let zero = _mm256_setzero_si256();
    permute_16_body_x4!(v, zero);
}

/// Exported zero-drift AVX2 $P_{20}$ audit symbol (expands `permute_20_body_x4!`).
///
/// # Safety
/// Caller must pass a valid pointer to `[__m256i; 8]` on an AVX2-capable CPU.
#[cfg(feature = "audit")]
#[no_mangle]
#[inline(never)]
#[target_feature(enable = "avx2")]
pub unsafe extern "C" fn nibblx512_audit_avx2_permute_20_inreg(v: &mut [__m256i; 8]) {
    let zero = _mm256_setzero_si256();
    permute_20_body_x4!(v, zero);
}

/// Exported zero-drift AVX2 $P_{32}$ audit symbol (expands `permute_32_body_x4!`).
///
/// # Safety
/// Caller must pass a valid pointer to `[__m256i; 8]` on an AVX2-capable CPU.
#[cfg(feature = "audit")]
#[no_mangle]
#[inline(never)]
#[target_feature(enable = "avx2")]
pub unsafe extern "C" fn nibblx512_audit_avx2_permute_32_inreg(v: &mut [__m256i; 8]) {
    let zero = _mm256_setzero_si256();
    permute_32_body_x4!(v, zero);
}
