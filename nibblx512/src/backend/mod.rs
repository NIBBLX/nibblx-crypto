//! Backend dispatcher for Scalar, x86-64 AVX2 (compile-time + `#![no_std]` runtime CPUID),
//! and ARM64 NEON permutations & fused 2-Pass SIV 4-chunk kernels.

pub mod scalar;

#[cfg(target_arch = "x86_64")]
pub mod avx2;

#[cfg(target_arch = "aarch64")]
pub mod neon;

use crate::state::SoaState4;
use crate::Profile;

/// Zero-dependency `#![no_std]` runtime AVX2 + OSXSAVE + XCR0[2:1] detector (cached in 1 `AtomicU8`).
///
/// Only compiled on `x86_64` when `target_feature = "avx2"` is NOT already enabled at compile time.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline(always)]
pub fn has_avx2_runtime() -> bool {
    #[cfg(miri)]
    {
        false
    }

    #[cfg(not(miri))]
    {
        use core::sync::atomic::{AtomicU8, Ordering};

        // 0 = uninitialized, 1 = no AVX2, 2 = AVX2 + OS YMM state verified
        static AVX2_STATE: AtomicU8 = AtomicU8::new(0);

        let cached = AVX2_STATE.load(Ordering::Relaxed);
        if cached != 0 {
            return cached == 2;
        }

        #[target_feature(enable = "xsave")]
        unsafe fn read_xcr0() -> u64 {
            unsafe { core::arch::x86_64::_xgetbv(0) }
        }

        let supported = unsafe {
            let leaf0 = core::arch::x86_64::__cpuid(0);
            if leaf0.eax < 7 {
                false
            } else {
                let leaf1 = core::arch::x86_64::__cpuid(1);
                let osxsave = (leaf1.ecx & (1 << 27)) != 0;
                let avx = (leaf1.ecx & (1 << 28)) != 0;
                if !osxsave || !avx {
                    false
                } else {
                    let xcr0 = read_xcr0();
                    if (xcr0 & 0x06) != 0x06 {
                        false
                    } else {
                        let leaf7 = core::arch::x86_64::__cpuid_count(7, 0);
                        (leaf7.ebx & (1 << 5)) != 0
                    }
                }
            }
        };

        AVX2_STATE.store(if supported { 2 } else { 1 }, Ordering::Relaxed);
        supported
    }
}

/// Optimal 4-way permutation dispatch for `ROUNDS` in `{16, 20, 32}` (`#![no_std]` safe).
#[inline(always)]
pub fn permute_4way<const ROUNDS: usize>(state: &mut SoaState4) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        unsafe { avx2::permute_4way::<ROUNDS>(state) };
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if has_avx2_runtime() {
            unsafe { avx2::permute_4way::<ROUNDS>(state) };
        } else {
            scalar::permute_4way_rounds(state, ROUNDS);
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { neon::permute_4way::<ROUNDS>(state) };
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    {
        scalar::permute_4way_rounds(state, ROUNDS);
    }
}

#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon")
)))]
fn siv_mac_4_full_chunks_scalar(
    soa: &mut SoaState4,
    chunks: [&[u8]; 4],
    k: &[u64; 4],
    ad: &[u64; 4],
    data_rounds: usize,
    init_rounds: usize,
) {
    use crate::constants::CASE_FULL;
    use crate::state::MorphicState;
    use crate::{CHUNK_SIZE, RATE_BYTES};

    let full_blocks = CHUNK_SIZE / RATE_BYTES;
    for q in 0..4 {
        let mut st = MorphicState::new([
            soa.lanes[0][q],
            soa.lanes[1][q],
            soa.lanes[2][q],
            soa.lanes[3][q],
            soa.lanes[4][q],
            soa.lanes[5][q],
            soa.lanes[6][q],
            soa.lanes[7][q],
        ]);
        scalar::permute_rounds(&mut st, init_rounds);
        st.xor_capacity_key(k);
        for i in 0..4 {
            st.lanes[i] ^= ad[i];
        }
        scalar::permute_rounds(&mut st, data_rounds);
        for b in 0..full_blocks {
            let off = b * RATE_BYTES;
            let blk = &chunks[q][off..off + RATE_BYTES];
            for i in 0..4 {
                st.lanes[i] ^= MorphicState::load_le64(&blk[8 * i..]);
            }
            if b + 1 < full_blocks {
                scalar::permute_rounds(&mut st, data_rounds);
            }
        }
        st.lanes[6] ^= CHUNK_SIZE as u64;
        st.lanes[7] ^= CASE_FULL;
        st.xor_capacity_key(k);
        scalar::permute_rounds(&mut st, init_rounds);
        for i in 0..4 {
            soa.lanes[i][q] = st.lanes[i] ^ k[i];
        }
    }
}

#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon")
)))]
fn siv_ctr_4_full_chunks_scalar(
    soa: &mut SoaState4,
    chunks: [&mut [u8]; 4],
    k: &[u64; 4],
    siv_tags: &[[u64; 4]; 4],
    data_rounds: usize,
    init_rounds: usize,
) {
    use crate::state::MorphicState;
    use crate::{CHUNK_SIZE, RATE_BYTES};

    let full_blocks = CHUNK_SIZE / RATE_BYTES;
    for q in 0..4 {
        let mut st = MorphicState::new([
            soa.lanes[0][q],
            soa.lanes[1][q],
            soa.lanes[2][q],
            soa.lanes[3][q],
            soa.lanes[4][q],
            soa.lanes[5][q],
            soa.lanes[6][q],
            soa.lanes[7][q],
        ]);
        scalar::permute_rounds(&mut st, init_rounds);
        st.xor_capacity_key(k);
        for i in 0..4 {
            st.lanes[i] ^= siv_tags[q][i];
        }
        scalar::permute_rounds(&mut st, init_rounds);
        for b in 0..full_blocks {
            let off = b * RATE_BYTES;
            let blk = &mut chunks[q][off..off + RATE_BYTES];
            for i in 0..4 {
                let w = MorphicState::load_le64(&blk[8 * i..]);
                MorphicState::store_le64(&mut blk[8 * i..], w ^ st.lanes[i]);
            }
            if b + 1 < full_blocks {
                scalar::permute_rounds(&mut st, data_rounds);
            }
        }
    }
}

/// Dispatches fused 4-chunk SIV Pass 1 (MAC) to AVX2, NEON, or Scalar.
#[inline(always)]
pub fn siv_mac_4_full_chunks(
    soa: &mut SoaState4,
    chunks: [&[u8]; 4],
    k: &[u64; 4],
    ad: &[u64; 4],
    profile: Profile,
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        match profile {
            Profile::EnterpriseSiv256 => unsafe {
                avx2::siv_mac_4_full_chunks::<16, 20>(soa, chunks, k, ad)
            },
            Profile::HighSecSiv256 => unsafe {
                avx2::siv_mac_4_full_chunks::<20, 20>(soa, chunks, k, ad)
            },
            Profile::SovereignMax256 => unsafe {
                avx2::siv_mac_4_full_chunks::<32, 32>(soa, chunks, k, ad)
            },
        }
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if has_avx2_runtime() {
            match profile {
                Profile::EnterpriseSiv256 => unsafe {
                    avx2::siv_mac_4_full_chunks::<16, 20>(soa, chunks, k, ad)
                },
                Profile::HighSecSiv256 => unsafe {
                    avx2::siv_mac_4_full_chunks::<20, 20>(soa, chunks, k, ad)
                },
                Profile::SovereignMax256 => unsafe {
                    avx2::siv_mac_4_full_chunks::<32, 32>(soa, chunks, k, ad)
                },
            }
        } else {
            siv_mac_4_full_chunks_scalar(
                soa,
                chunks,
                k,
                ad,
                profile.data_rounds(),
                profile.init_rounds(),
            );
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        match profile {
            Profile::EnterpriseSiv256 => unsafe {
                neon::siv_mac_4_full_chunks::<16, 20>(soa, chunks, k, ad)
            },
            Profile::HighSecSiv256 => unsafe {
                neon::siv_mac_4_full_chunks::<20, 20>(soa, chunks, k, ad)
            },
            Profile::SovereignMax256 => unsafe {
                neon::siv_mac_4_full_chunks::<32, 32>(soa, chunks, k, ad)
            },
        }
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    {
        siv_mac_4_full_chunks_scalar(
            soa,
            chunks,
            k,
            ad,
            profile.data_rounds(),
            profile.init_rounds(),
        );
    }
}

/// Dispatches fused 4-chunk SIV Pass 2 (CTR) to AVX2, NEON, or Scalar.
#[inline(always)]
pub fn siv_ctr_4_full_chunks(
    soa: &mut SoaState4,
    chunks: [&mut [u8]; 4],
    k: &[u64; 4],
    siv_tags: &[[u64; 4]; 4],
    profile: Profile,
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        match profile {
            Profile::EnterpriseSiv256 => unsafe {
                avx2::siv_ctr_4_full_chunks::<16, 20>(soa, chunks, k, siv_tags)
            },
            Profile::HighSecSiv256 => unsafe {
                avx2::siv_ctr_4_full_chunks::<20, 20>(soa, chunks, k, siv_tags)
            },
            Profile::SovereignMax256 => unsafe {
                avx2::siv_ctr_4_full_chunks::<32, 32>(soa, chunks, k, siv_tags)
            },
        }
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if has_avx2_runtime() {
            match profile {
                Profile::EnterpriseSiv256 => unsafe {
                    avx2::siv_ctr_4_full_chunks::<16, 20>(soa, chunks, k, siv_tags)
                },
                Profile::HighSecSiv256 => unsafe {
                    avx2::siv_ctr_4_full_chunks::<20, 20>(soa, chunks, k, siv_tags)
                },
                Profile::SovereignMax256 => unsafe {
                    avx2::siv_ctr_4_full_chunks::<32, 32>(soa, chunks, k, siv_tags)
                },
            }
        } else {
            siv_ctr_4_full_chunks_scalar(
                soa,
                chunks,
                k,
                siv_tags,
                profile.data_rounds(),
                profile.init_rounds(),
            );
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        match profile {
            Profile::EnterpriseSiv256 => unsafe {
                neon::siv_ctr_4_full_chunks::<16, 20>(soa, chunks, k, siv_tags)
            },
            Profile::HighSecSiv256 => unsafe {
                neon::siv_ctr_4_full_chunks::<20, 20>(soa, chunks, k, siv_tags)
            },
            Profile::SovereignMax256 => unsafe {
                neon::siv_ctr_4_full_chunks::<32, 32>(soa, chunks, k, siv_tags)
            },
        }
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    {
        siv_ctr_4_full_chunks_scalar(
            soa,
            chunks,
            k,
            siv_tags,
            profile.data_rounds(),
            profile.init_rounds(),
        );
    }
}
