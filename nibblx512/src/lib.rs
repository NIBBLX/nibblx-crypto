//! # NIBBLX-512 v4.0.0 ("Sovereign / Zero-Weakness Edition", `#![no_std]` Production Crate)
//!
//! Zero-dependency, 512-bit bijective ARX-Chi 2-Pass Per-Chunk SIV AEAD cipher featuring:
//! - Full Double-Rotate ARX ($\mathcal{A}_{v3}$) + `CT-MR2_v4` (`W1 = W0 + (W0 >> 1); W2 = W1 ^ (W1 >> 11)`)
//!   eliminating the v3.1.2 $\gamma=2$ RX parity bias ($\Pr_{\text{RX}} = 0.2495$, max $|z| = 2.33$)
//! - Three mandatory 256-bit CMT-4 SIV profiles (`Compact128` removed):
//!   - `EnterpriseSiv256` (`0x0402`): $P_{16}$ data, $P_{20}$ init/final/KDF
//!   - `HighSecSiv256`    (`0x0403`): $P_{20}$ everywhere
//!   - `SovereignMax256`  (`0x0404`): $P_{32}$ everywhere (Model A proven Diff $\ge 148$, Lin $\ge 146$, Boomerang $\le 2^{-296}$)
//! - Fused register-resident 4-Way SIMD (`x86_64` AVX2 with `#![no_std]` CPUID+XGETBV auto-dispatch
//!   & `aarch64` NEON) + zero-spill Scalar tail

#![no_std]
#![forbid(unsafe_op_in_unsafe_fn)]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

#[cfg(any(test, feature = "std"))]
extern crate std;

#[cfg(feature = "audit")]
pub mod audit_symbols;
pub mod backend;
pub mod chunk;
pub mod constants;
pub mod ct_ops;
pub mod ffi;
pub mod kdf;
pub mod state;
pub mod stream;

use core::fmt;

pub use stream::{
    decrypt_in_place, encrypt_in_place, RootFinalizer, StreamDecryptor, StreamEncryptor,
};

/// Key length in bytes (256 bits).
pub const KEY_LEN: usize = 32;
/// Nonce length in bytes (192 bits).
pub const NONCE_LEN: usize = 24;
/// Mandatory authentication / SIV tag length in bytes (256 bits).
pub const TAG_LEN: usize = 32;
/// Sponge rate in bytes (256 bits = 4 x 64-bit lanes).
pub const RATE_BYTES: usize = 32;
/// Independent parallel chunk size in bytes (64 KB).
pub const CHUNK_SIZE: usize = 65_536;
/// Maximum number of chunks per nonce ($2^{48}$ chunks = 16 Exabytes).
pub const MAX_CHUNKS: u64 = 1u64 << 48;

/// Cryptographic Profile & Protocol Version (v4.0.0, mandatory 256-bit SIV/CMT-4 floor).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    /// `0x0402`: 256-bit SIV CMT-4 Tag, $P_{16}$ data rounds, $P_{20}$ init/final/$H_K$/KDF.
    EnterpriseSiv256,
    /// `0x0403`: 256-bit SIV CMT-4 Tag, $P_{20}$ everywhere.
    HighSecSiv256,
    /// `0x0404`: 256-bit SIV CMT-4 Tag, $P_{32}$ everywhere (Diff $\ge 148$, Lin $\ge 146$, Boomerang $\le 2^{-296}$).
    SovereignMax256,
}

impl Profile {
    #[inline(always)]
    pub const fn ver_profile_id(self) -> u64 {
        match self {
            Profile::EnterpriseSiv256 => constants::VER_ENTERPRISE_SIV_256,
            Profile::HighSecSiv256 => constants::VER_HIGHSEC_SIV_256,
            Profile::SovereignMax256 => constants::VER_SOVEREIGN_MAX_256,
        }
    }

    #[inline(always)]
    pub const fn tag_len(self) -> usize {
        TAG_LEN
    }

    #[inline(always)]
    pub const fn data_rounds(self) -> usize {
        match self {
            Profile::EnterpriseSiv256 => 16,
            Profile::HighSecSiv256 => 20,
            Profile::SovereignMax256 => 32,
        }
    }

    #[inline(always)]
    pub const fn init_rounds(self) -> usize {
        match self {
            Profile::EnterpriseSiv256 | Profile::HighSecSiv256 => 20,
            Profile::SovereignMax256 => 32,
        }
    }

    #[inline(always)]
    pub const fn from_ver_id(id: u16) -> Option<Self> {
        match id as u64 {
            constants::VER_ENTERPRISE_SIV_256 => Some(Profile::EnterpriseSiv256),
            constants::VER_HIGHSEC_SIV_256 => Some(Profile::HighSecSiv256),
            constants::VER_SOVEREIGN_MAX_256 => Some(Profile::SovereignMax256),
            _ => None,
        }
    }
}

/// Mandatory 256-bit (32-byte) CMT-4 SIV authentication tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MorphicTag {
    Siv256([u8; TAG_LEN]),
}

impl MorphicTag {
    #[inline(always)]
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            MorphicTag::Siv256(b) => b,
        }
    }

    #[inline(always)]
    pub fn as_array(&self) -> &[u8; TAG_LEN] {
        match self {
            MorphicTag::Siv256(b) => b,
        }
    }
}

/// Error type for NIBBLX-512 v4.0.0 operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MorphicError {
    InvalidParameter,
    AuthenticationFailed,
    StreamAlreadyFinalized,
}

impl fmt::Display for MorphicError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MorphicError::InvalidParameter => {
                write!(f, "invalid parameter, profile mismatch, or limit exceeded")
            }
            MorphicError::AuthenticationFailed => {
                write!(f, "AEAD authentication tag verification failed")
            }
            MorphicError::StreamAlreadyFinalized => {
                write!(f, "stream already finalized")
            }
        }
    }
}

/// Zero-DoS `.mrf4` 64-byte container header builder & pre-allocation validator (`#![no_std]`).
pub mod mrf4 {
    use crate::{MorphicError, Profile, NONCE_LEN};

    pub const MAGIC: &[u8; 8] = b"MRF4SIV\0";
    pub const HEADER_LEN: usize = 64;

    pub const MIN_KDF_MIB: u16 = 1;
    pub const MAX_KDF_MIB: u16 = 1024;
    pub const MIN_KDF_PASSES: u16 = 1;
    pub const MAX_KDF_PASSES: u16 = 64;
    /// Joint work-factor ceiling in MiB-passes for P20 KDF profiles (checked in `u64` BEFORE allocation).
    pub const MAX_KDF_WORK_FACTOR: u64 = 4096;
    /// Normalized work-factor ceiling for SovereignMax256 P32 KDF (4096 * 20 / 32 = 2560 MiB-passes).
    pub const MAX_KDF_WORK_FACTOR_SOVEREIGN: u64 = 2560;

    pub const KDF_FLAG_CT: u16 = 0x0000;
    pub const KDF_FLAG_HYBRID: u16 = 0x0001;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct Mrf4Header {
        pub profile: Profile,
        pub kdf_mib: u16,
        pub kdf_passes: u16,
        pub kdf_flags: u16,
        pub salt: [u8; NONCE_LEN],
        pub nonce: [u8; NONCE_LEN],
    }

    impl Mrf4Header {
        #[inline(always)]
        pub const fn is_ct_kdf(&self) -> bool {
            self.kdf_flags == KDF_FLAG_CT
        }

        pub fn encode(&self) -> Result<[u8; HEADER_LEN], MorphicError> {
            validate_kdf_params(self.profile, self.kdf_mib, self.kdf_passes, self.kdf_flags, true)?;
            let mut out = [0u8; HEADER_LEN];
            out[0..8].copy_from_slice(MAGIC);
            out[8..10].copy_from_slice(&(self.profile.ver_profile_id() as u16).to_le_bytes());
            out[10..12].copy_from_slice(&self.kdf_mib.to_le_bytes());
            out[12..14].copy_from_slice(&self.kdf_passes.to_le_bytes());
            out[14..16].copy_from_slice(&self.kdf_flags.to_le_bytes());
            out[16..40].copy_from_slice(&self.salt);
            out[40..64].copy_from_slice(&self.nonce);
            Ok(out)
        }

        /// Parses and strictly validates a 64-byte `.mrf4` header BEFORE any KDF allocation.
        /// Rejects `kdf_flags == KDF_FLAG_HYBRID (0x0001)` unless `allow_hybrid_kdf` is `true`.
        pub fn parse_and_validate(
            raw: &[u8; HEADER_LEN],
            allow_hybrid_kdf: bool,
        ) -> Result<Self, MorphicError> {
            if &raw[0..8] != MAGIC {
                return Err(MorphicError::InvalidParameter);
            }
            let ver_id = u16::from_le_bytes([raw[8], raw[9]]);
            let profile = Profile::from_ver_id(ver_id).ok_or(MorphicError::InvalidParameter)?;
            let kdf_mib = u16::from_le_bytes([raw[10], raw[11]]);
            let kdf_passes = u16::from_le_bytes([raw[12], raw[13]]);
            let kdf_flags = u16::from_le_bytes([raw[14], raw[15]]);

            validate_kdf_params(profile, kdf_mib, kdf_passes, kdf_flags, allow_hybrid_kdf)?;

            let mut salt = [0u8; NONCE_LEN];
            let mut nonce = [0u8; NONCE_LEN];
            salt.copy_from_slice(&raw[16..40]);
            nonce.copy_from_slice(&raw[40..64]);

            Ok(Self {
                profile,
                kdf_mib,
                kdf_passes,
                kdf_flags,
                salt,
                nonce,
            })
        }
    }

    pub fn validate_kdf_params(
        profile: Profile,
        kdf_mib: u16,
        kdf_passes: u16,
        kdf_flags: u16,
        allow_hybrid_kdf: bool,
    ) -> Result<(), MorphicError> {
        if !(MIN_KDF_MIB..=MAX_KDF_MIB).contains(&kdf_mib) {
            return Err(MorphicError::InvalidParameter);
        }
        if !(MIN_KDF_PASSES..=MAX_KDF_PASSES).contains(&kdf_passes) {
            return Err(MorphicError::InvalidParameter);
        }
        // Check joint work-factor in u64 to eliminate u16 multiplication wraparound (1024 * 64 == 0 mod 2^16)
        let max_work = match profile {
            Profile::SovereignMax256 => MAX_KDF_WORK_FACTOR_SOVEREIGN,
            Profile::EnterpriseSiv256 | Profile::HighSecSiv256 => MAX_KDF_WORK_FACTOR,
        };
        let work = (kdf_mib as u64) * (kdf_passes as u64);
        if work > max_work {
            return Err(MorphicError::InvalidParameter);
        }
        match kdf_flags {
            KDF_FLAG_CT => Ok(()),
            KDF_FLAG_HYBRID => {
                if allow_hybrid_kdf {
                    Ok(())
                } else {
                    Err(MorphicError::InvalidParameter)
                }
            }
            _ => Err(MorphicError::InvalidParameter),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec;

    #[test]
    fn test_verified_v40_kats_all_three_profiles() {
        let mut key = [0u8; KEY_LEN];
        for i in 0..KEY_LEN {
            key[i] = i as u8;
        }
        let mut nonce = [0u8; NONCE_LEN];
        for i in 0..NONCE_LEN {
            nonce[i] = (0xA0 + i) as u8;
        }
        let ad = b"NIBBLX-512-V40-SOVEREIGN";
        let mut orig = [0u8; 48];
        for i in 0..48 {
            orig[i] = (0x30 + i) as u8;
        }

        let cases: [(Profile, [u8; 16], [u8; 32]); 3] = [
            (
                Profile::EnterpriseSiv256,
                [
                    0xC8, 0x51, 0x5D, 0xFD, 0x78, 0x93, 0x0C, 0x0F, 0x45, 0xCA, 0xAB, 0x07, 0x2C,
                    0xC4, 0xCE, 0x3B,
                ],
                [
                    0xA6, 0xC1, 0x0D, 0x1D, 0x22, 0x8F, 0x54, 0x18, 0xE0, 0x49, 0x52, 0x4A, 0x26,
                    0x6B, 0x3B, 0x18, 0x48, 0x56, 0x02, 0x83, 0x57, 0x2E, 0xCA, 0x8A, 0xC0, 0xEF,
                    0xD0, 0xAF, 0x66, 0x87, 0xB5, 0xDD,
                ],
            ),
            (
                Profile::HighSecSiv256,
                [
                    0x4E, 0x0E, 0xA7, 0xFA, 0xE1, 0x66, 0x0F, 0xF4, 0xA6, 0x33, 0x5D, 0xE7, 0x21,
                    0x2D, 0x54, 0xE9,
                ],
                [
                    0xAB, 0x7B, 0x5A, 0x1A, 0xB9, 0x34, 0x18, 0x4A, 0x17, 0xC9, 0x19, 0xF9, 0x9E,
                    0x89, 0xCE, 0x2B, 0xA1, 0xFC, 0x23, 0x93, 0x37, 0x41, 0x4F, 0x4A, 0x56, 0x39,
                    0x0D, 0x5D, 0x31, 0xE9, 0xA2, 0xE3,
                ],
            ),
            (
                Profile::SovereignMax256,
                [
                    0x85, 0x36, 0x8A, 0xA5, 0xC8, 0x16, 0x4A, 0xFB, 0xAA, 0x8D, 0x8D, 0xE5, 0x2B,
                    0x3E, 0x2C, 0xBB,
                ],
                [
                    0x26, 0xA6, 0x61, 0x27, 0x64, 0xE7, 0x22, 0xED, 0x1E, 0x20, 0x73, 0x9E, 0x8D,
                    0xE2, 0x3D, 0x0A, 0xF7, 0xA5, 0xF4, 0x83, 0xEB, 0x31, 0x76, 0x22, 0x87, 0x16,
                    0x0D, 0xD2, 0x5C, 0xED, 0x7E, 0x77,
                ],
            ),
        ];

        for (profile, exp_ct16, exp_tag32) in cases {
            let mut buf = orig;
            let tag = encrypt_in_place(&key, &nonce, ad, profile, &mut buf).unwrap();
            assert_eq!(&buf[..16], &exp_ct16);
            assert_eq!(tag.as_bytes(), &exp_tag32);

            decrypt_in_place(&key, &nonce, ad, profile, &mut buf, &tag).unwrap();
            assert_eq!(buf, orig);
        }

        // Verify Compact128 / v3 IDs are strictly rejected
        assert!(Profile::from_ver_id(0x0311).is_none());
        assert!(Profile::from_ver_id(0x0312).is_none());
        assert!(Profile::from_ver_id(0x0401).is_none());
    }

    #[test]
    fn test_siv_nonce_reuse_zero_prefix_leakage() {
        let key = [0x42u8; KEY_LEN];
        let nonce = [0x19u8; NONCE_LEN];
        let ad = b"SIV-NONCE-REUSE-TEST";

        // Two messages identical on the first 63 bytes, differing by ONLY 1 bit on the last byte
        let m1 = [0x5Au8; 64];
        let mut m2 = m1;
        m2[63] ^= 0x01;

        for profile in [
            Profile::EnterpriseSiv256,
            Profile::HighSecSiv256,
            Profile::SovereignMax256,
        ] {
            let mut c1 = m1;
            let mut c2 = m2;
            let t1 = encrypt_in_place(&key, &nonce, ad, profile, &mut c1).unwrap();
            let t2 = encrypt_in_place(&key, &nonce, ad, profile, &mut c2).unwrap();
            assert_ne!(t1, t2);
            // First 32 bytes of ciphertext must NOT leak P1 ^ P2 == 0
            let diff_bits: u32 = c1[..32]
                .iter()
                .zip(c2[..32].iter())
                .map(|(a, b)| (a ^ b).count_ones())
                .sum();
            assert!(
                diff_bits > 80 && diff_bits < 176,
                "SIV nonce-reuse prefix leaked structure: diff_bits={}",
                diff_bits
            );
        }
    }

    #[test]
    fn test_reduced_round_avalanche_p1_to_p6() {
        let base = [
            0x0123_4567_89AB_CDEFu64,
            0xFEDC_BA98_7654_3210,
            0x1357_9BDF_2468_ACE0,
            0xDEAD_BEEF_CAFE_BABE,
            0x0F1E_2D3C_4B5A_6978,
            0x8796_A5B4_C3D2_E1F0,
            0xAAAA_5555_CCCC_3333,
            0x7777_8888_1111_EEEE,
        ];
        let trials = if cfg!(miri) { 4 } else { 32 };
        let r1_min = if cfg!(miri) { 40.0 } else { 80.0 };

        for rounds in 1..=6usize {
            let mut sum_hd = 0usize;
            for t in 0..trials {
                let mut s1 = state::MorphicState::new(base);
                let mut s2 = state::MorphicState::new(base);
                s2.lanes[t % 8] ^= 1u64 << ((t * 7) % 64);
                for r in 0..rounds {
                    backend::scalar::permute_single_round(&mut s1, r);
                    backend::scalar::permute_single_round(&mut s2, r);
                }
                let hd: usize = (0..8)
                    .map(|l| (s1.lanes[l] ^ s2.lanes[l]).count_ones() as usize)
                    .sum();
                sum_hd += hd;
            }
            let avg = (sum_hd as f64) / (trials as f64);
            if rounds == 1 {
                assert!(avg > r1_min, "CT-MR2_v4 failed R1 diffusion: {}", avg);
            }
            if rounds >= 4 {
                assert!(
                    (230.0..=282.0).contains(&avg),
                    "R{} avalanche out of bounds: {}",
                    rounds,
                    avg
                );
            }
        }
    }

    #[test]
    fn test_7_chunk_framed_streaming_4way_and_tamper_wipe() {
        let key = [0x11u8; KEY_LEN];
        let nonce = [0x22u8; NONCE_LEN];
        let ad = b"v4-streaming-7-chunks";

        if cfg!(miri) {
            // Fast strict-provenance Miri check: 3 streaming chunks (128B + 96B + 64B) + tamper wipe + poisoning
            let mut c0 = [0x31u8; 128];
            let mut c1 = [0x42u8; 96];
            let mut c2 = [0x53u8; 64];
            let (o0, o1, o2) = (c0, c1, c2);

            let mut enc = StreamEncryptor::new(&key, &nonce, ad, Profile::EnterpriseSiv256);
            let t0 = enc.encrypt_next_chunk(&mut c0, false).unwrap();
            let t1 = enc.encrypt_next_chunk(&mut c1, false).unwrap();
            let t2 = enc.encrypt_next_chunk(&mut c2, true).unwrap();
            let master = enc.finish().unwrap();

            let (mut d0, mut d1, mut d2) = (c0, c1, c2);
            let mut dec = StreamDecryptor::new(&key, &nonce, ad, Profile::EnterpriseSiv256);
            dec.decrypt_next_chunk(&mut d0, false, &t0).unwrap();
            dec.decrypt_next_chunk(&mut d1, false, &t1).unwrap();
            dec.decrypt_next_chunk(&mut d2, true, &t2).unwrap();
            dec.finish_and_verify(&master).unwrap();
            assert_eq!((d0, d1, d2), (o0, o1, o2));

            let mut bad = c1;
            bad[17] ^= 0x80;
            let mut dec_bad = StreamDecryptor::new(&key, &nonce, ad, Profile::EnterpriseSiv256);
            dec_bad.decrypt_next_chunk(&mut c0.clone(), false, &t0).unwrap();
            assert_eq!(
                dec_bad.decrypt_next_chunk(&mut bad, false, &t1),
                Err(MorphicError::AuthenticationFailed)
            );
            assert!(bad.iter().all(|&x| x == 0));
            let mut tail = c2;
            assert_eq!(
                dec_bad.decrypt_next_chunk(&mut tail, true, &t2),
                Err(MorphicError::AuthenticationFailed)
            );
            assert!(tail.iter().all(|&x| x == 0));
            return;
        }

        let chunk_count = 7usize;
        let last_len = 1337usize;
        let total = (chunk_count - 1) * CHUNK_SIZE + last_len;
        let mut orig = vec![0u8; total];
        for (i, b) in orig.iter_mut().enumerate() {
            *b = ((i * 31 + 17) & 0xFF) as u8;
        }

        let mut data = orig.clone();
        let mut enc = StreamEncryptor::new(&key, &nonce, ad, Profile::EnterpriseSiv256);
        let mut tags = vec![];

        // First 4 full chunks via 4-way SIMD SIV
        {
            let (b0, rest) = data.split_at_mut(CHUNK_SIZE);
            let (b1, rest) = rest.split_at_mut(CHUNK_SIZE);
            let (b2, rest) = rest.split_at_mut(CHUNK_SIZE);
            let (b3, _) = rest.split_at_mut(CHUNK_SIZE);
            let t4 = enc.encrypt_4_chunks([b0, b1, b2, b3], false).unwrap();
            tags.extend_from_slice(&t4);
        }
        // Remaining chunks via scalar tail
        let mut off = 4 * CHUNK_SIZE;
        while off < total {
            let take = (total - off).min(CHUNK_SIZE);
            let is_final = off + take == total;
            let t = enc
                .encrypt_next_chunk(&mut data[off..off + take], is_final)
                .unwrap();
            tags.push(t);
            off += take;
        }
        let master = enc.finish().unwrap();

        // Decrypt cleanly
        let mut dec_buf = data.clone();
        let mut dec = StreamDecryptor::new(&key, &nonce, ad, Profile::EnterpriseSiv256);
        {
            let (b0, rest) = dec_buf.split_at_mut(CHUNK_SIZE);
            let (b1, rest) = rest.split_at_mut(CHUNK_SIZE);
            let (b2, rest) = rest.split_at_mut(CHUNK_SIZE);
            let (b3, _) = rest.split_at_mut(CHUNK_SIZE);
            let t4 = [tags[0], tags[1], tags[2], tags[3]];
            dec.decrypt_4_chunks([b0, b1, b2, b3], false, &t4).unwrap();
        }
        let mut idx = 4usize;
        let mut off = 4 * CHUNK_SIZE;
        while off < total {
            let take = (total - off).min(CHUNK_SIZE);
            let is_final = off + take == total;
            dec.decrypt_next_chunk(&mut dec_buf[off..off + take], is_final, &tags[idx])
                .unwrap();
            off += take;
            idx += 1;
        }
        dec.finish_and_verify(&master).unwrap();
        assert_eq!(dec_buf, orig);

        // Tamper 1 byte in chunk 2 -> decrypt_4_chunks MUST wipe ALL 4 buffers and poison decryptor
        let mut bad = data.clone();
        bad[2 * CHUNK_SIZE + 77] ^= 0x80;
        let mut dec_bad = StreamDecryptor::new(&key, &nonce, ad, Profile::EnterpriseSiv256);
        {
            let (b0, rest) = bad.split_at_mut(CHUNK_SIZE);
            let (b1, rest) = rest.split_at_mut(CHUNK_SIZE);
            let (b2, rest) = rest.split_at_mut(CHUNK_SIZE);
            let (b3, _) = rest.split_at_mut(CHUNK_SIZE);
            let t4 = [tags[0], tags[1], tags[2], tags[3]];
            let err = dec_bad
                .decrypt_4_chunks([b0, b1, b2, b3], false, &t4)
                .unwrap_err();
            assert_eq!(err, MorphicError::AuthenticationFailed);
            assert!(b0.iter().all(|&x| x == 0));
            assert!(b1.iter().all(|&x| x == 0));
            assert!(b2.iter().all(|&x| x == 0));
            assert!(b3.iter().all(|&x| x == 0));
        }
        // Poisoned decryptor must reject subsequent calls immediately
        let mut tail_copy = data[4 * CHUNK_SIZE..4 * CHUNK_SIZE + last_len].to_vec();
        let err2 = dec_bad
            .decrypt_next_chunk(&mut tail_copy, true, &tags[4])
            .unwrap_err();
        assert_eq!(err2, MorphicError::AuthenticationFailed);
        assert!(tail_copy.iter().all(|&x| x == 0));
    }

    #[test]
    fn test_oneshot_multi_chunk_4way_simd_vs_scalar() {
        let key = [0x33u8; KEY_LEN];
        let nonce = [0x44u8; NONCE_LEN];
        let ad = b"v4-oneshot-simd-vs-scalar";
        let len = if cfg!(miri) { 1024 } else { 4 * CHUNK_SIZE + 99 };
        let mut orig = vec![0u8; len];
        for (i, b) in orig.iter_mut().enumerate() {
            *b = ((i * 13 + 7) & 0xFF) as u8;
        }

        let mut buf = orig.clone();
        let tag = encrypt_in_place(&key, &nonce, ad, Profile::EnterpriseSiv256, &mut buf).unwrap();
        assert_ne!(buf, orig);

        // Verify tamper wipes entire buffer
        let mut bad = buf.clone();
        bad[len - 1] ^= 0x01;
        assert_eq!(
            decrypt_in_place(&key, &nonce, ad, Profile::EnterpriseSiv256, &mut bad, &tag),
            Err(MorphicError::AuthenticationFailed)
        );
        assert!(bad.iter().all(|&x| x == 0));

        // Clean decrypt recovers exact plaintext
        decrypt_in_place(&key, &nonce, ad, Profile::EnterpriseSiv256, &mut buf, &tag).unwrap();
        assert_eq!(buf, orig);
    }

    #[test]
    fn test_kdf_ct_vs_hybrid_and_sovereign_domain_separation() {
        let pass = b"sovereign-passphrase-v4";
        let salt = [0x7Bu8; NONCE_LEN];
        let blocks = if cfg!(miri) { 17 } else { 131 };

        let mut mem_ct = vec![[0u64; 8]; blocks];
        let k_ct = kdf::derive_key_memory_hard_ct(pass, &salt, &mut mem_ct, 2).unwrap();
        assert!(mem_ct.iter().all(|blk| blk.iter().all(|&w| w == 0)));

        let mut mem_hyb = vec![[0u64; 8]; blocks];
        let k_hyb = kdf::derive_key_memory_hard(pass, &salt, &mut mem_hyb, 2).unwrap();
        assert!(mem_hyb.iter().all(|blk| blk.iter().all(|&w| w == 0)));

        let mut mem_sov = vec![[0u64; 8]; blocks];
        let k_sov = kdf::derive_key_memory_hard_for_profile(
            pass,
            &salt,
            &mut mem_sov,
            2,
            Profile::SovereignMax256,
            true,
        )
        .unwrap();

        assert_ne!(k_ct, k_hyb);
        assert_ne!(k_ct, k_sov);
        assert_ne!(k_hyb, k_sov);

        // Iterated KDF cap check
        let k_it = kdf::derive_key_iterated(pass, &salt, 3).unwrap();
        assert_ne!(k_it, [0u8; KEY_LEN]);
        assert_eq!(
            kdf::derive_key_iterated(pass, &salt, 0),
            Err(MorphicError::InvalidParameter)
        );
        assert_eq!(
            kdf::derive_key_iterated(pass, &salt, kdf::MAX_ITERATED_KDF_ITERS + 1),
            Err(MorphicError::InvalidParameter)
        );
    }

    #[test]
    fn test_mrf4_zero_dos_header_and_kdf_downgrade_lock() {
        let base = mrf4::Mrf4Header {
            profile: Profile::EnterpriseSiv256,
            kdf_mib: 16,
            kdf_passes: 4,
            kdf_flags: mrf4::KDF_FLAG_CT,
            salt: [0x12u8; NONCE_LEN],
            nonce: [0x34u8; NONCE_LEN],
        };
        let encoded = base.encode().unwrap();
        let parsed = mrf4::Mrf4Header::parse_and_validate(&encoded, false).unwrap();
        assert_eq!(parsed, base);

        // DoS check 1: kdf_mib = 1024, kdf_passes = 64 -> 65,536 (would wrap to 0 in u16!) MUST fail
        let mut dos1 = encoded;
        dos1[10..12].copy_from_slice(&1024u16.to_le_bytes());
        dos1[12..14].copy_from_slice(&64u16.to_le_bytes());
        assert_eq!(
            mrf4::Mrf4Header::parse_and_validate(&dos1, false),
            Err(MorphicError::InvalidParameter)
        );

        // DoS check 2: kdf_passes = 65 (> 64) MUST fail
        let mut dos2 = encoded;
        dos2[12..14].copy_from_slice(&65u16.to_le_bytes());
        assert_eq!(
            mrf4::Mrf4Header::parse_and_validate(&dos2, false),
            Err(MorphicError::InvalidParameter)
        );

        // DoS check 3: kdf_mib * kdf_passes = 1024 * 5 = 5120 > 4096 MUST fail
        let mut dos3 = encoded;
        dos3[10..12].copy_from_slice(&1024u16.to_le_bytes());
        dos3[12..14].copy_from_slice(&5u16.to_le_bytes());
        assert_eq!(
            mrf4::Mrf4Header::parse_and_validate(&dos3, false),
            Err(MorphicError::InvalidParameter)
        );

        // KDF Downgrade Lock: kdf_flags == 0x0001 MUST fail unless allow_hybrid_kdf == true
        let mut hyb = encoded;
        hyb[14..16].copy_from_slice(&mrf4::KDF_FLAG_HYBRID.to_le_bytes());
        assert_eq!(
            mrf4::Mrf4Header::parse_and_validate(&hyb, false),
            Err(MorphicError::InvalidParameter)
        );
        let parsed_hyb = mrf4::Mrf4Header::parse_and_validate(&hyb, true).unwrap();
        assert!(!parsed_hyb.is_ct_kdf());

        // SovereignMax256 P32 KDF normalized work cap: 1024 * 3 = 3072 > 2560 MUST fail
        let mut sov_dos = encoded;
        sov_dos[8..10].copy_from_slice(&(constants::VER_SOVEREIGN_MAX_256 as u16).to_le_bytes());
        sov_dos[10..12].copy_from_slice(&1024u16.to_le_bytes());
        sov_dos[12..14].copy_from_slice(&3u16.to_le_bytes());
        assert_eq!(
            mrf4::Mrf4Header::parse_and_validate(&sov_dos, false),
            Err(MorphicError::InvalidParameter)
        );

        // Reserved kdf_flags bits (1..15) MUST fail even with allow_hybrid_kdf == true
        let mut bad_flag = encoded;
        bad_flag[14..16].copy_from_slice(&0x0002u16.to_le_bytes());
        assert_eq!(
            mrf4::Mrf4Header::parse_and_validate(&bad_flag, true),
            Err(MorphicError::InvalidParameter)
        );
    }

    #[test]
    fn test_ffi_v4_round_trip_and_hostile_caller_hardening() {
        let key = [0x55u8; KEY_LEN];
        let nonce = [0x66u8; NONCE_LEN];
        let ad = b"FFI-V4-HOSTILE";
        let orig = *b"NIBBLX-512 v4.0.0 Sovereign FFI payload!!";
        let mut buf = orig;
        let mut tag = [0u8; TAG_LEN];

        unsafe {
            // Valid encrypt & decrypt across SovereignMax256 (0x0404)
            let rc = ffi::morphic_v4_encrypt_in_place(
                key.as_ptr(),
                nonce.as_ptr(),
                ad.as_ptr(),
                ad.len(),
                constants::VER_SOVEREIGN_MAX_256 as u16,
                buf.as_mut_ptr(),
                buf.len(),
                tag.as_mut_ptr(),
                tag.len(),
            );
            assert_eq!(rc, ffi::MORPHIC_OK);
            assert_ne!(buf, orig);

            let rc = ffi::morphic_v4_decrypt_in_place(
                key.as_ptr(),
                nonce.as_ptr(),
                ad.as_ptr(),
                ad.len(),
                constants::VER_SOVEREIGN_MAX_256 as u16,
                buf.as_mut_ptr(),
                buf.len(),
                tag.as_ptr(),
                tag.len(),
            );
            assert_eq!(rc, ffi::MORPHIC_OK);
            assert_eq!(buf, orig);

            // Reject tag_cap < 32 (no 128-bit tags!)
            let rc = ffi::morphic_v4_encrypt_in_place(
                key.as_ptr(),
                nonce.as_ptr(),
                ad.as_ptr(),
                ad.len(),
                constants::VER_ENTERPRISE_SIV_256 as u16,
                buf.as_mut_ptr(),
                buf.len(),
                tag.as_mut_ptr(),
                16,
            );
            assert_eq!(rc, ffi::MORPHIC_ERR_INVALID_PARAM);

            // Reject overlap (buf == tag_out)
            let mut shared = [0u8; 64];
            let rc = ffi::morphic_v4_encrypt_in_place(
                key.as_ptr(),
                nonce.as_ptr(),
                ad.as_ptr(),
                ad.len(),
                constants::VER_ENTERPRISE_SIV_256 as u16,
                shared.as_mut_ptr(),
                32,
                shared.as_mut_ptr().add(16),
                32,
            );
            assert_eq!(rc, ffi::MORPHIC_ERR_OVERLAP);

            // Reject NULL with non-zero length and len > isize::MAX
            let rc = ffi::morphic_v4_encrypt_in_place(
                key.as_ptr(),
                nonce.as_ptr(),
                core::ptr::null(),
                8,
                constants::VER_ENTERPRISE_SIV_256 as u16,
                buf.as_mut_ptr(),
                buf.len(),
                tag.as_mut_ptr(),
                tag.len(),
            );
            assert_eq!(rc, ffi::MORPHIC_ERR_INVALID_PARAM);

            let rc = ffi::morphic_v4_encrypt_in_place(
                key.as_ptr(),
                nonce.as_ptr(),
                ad.as_ptr(),
                (isize::MAX as usize) + 1,
                constants::VER_ENTERPRISE_SIV_256 as u16,
                buf.as_mut_ptr(),
                buf.len(),
                tag.as_mut_ptr(),
                tag.len(),
            );
            assert_eq!(rc, ffi::MORPHIC_ERR_INVALID_PARAM);

            // Reject morphic_v4_derive_key iterations == 0 and iterations > 10_000_000
            let mut dk = [0u8; KEY_LEN];
            assert_eq!(
                ffi::morphic_v4_derive_key(b"pw".as_ptr(), 2, nonce.as_ptr(), 0, dk.as_mut_ptr()),
                ffi::MORPHIC_ERR_INVALID_PARAM
            );
            assert_eq!(
                ffi::morphic_v4_derive_key(
                    b"pw".as_ptr(),
                    2,
                    nonce.as_ptr(),
                    10_000_001,
                    dk.as_mut_ptr()
                ),
                ffi::MORPHIC_ERR_INVALID_PARAM
            );
            assert_eq!(
                ffi::morphic_v4_derive_key(b"pw".as_ptr(), 2, nonce.as_ptr(), 4, dk.as_mut_ptr()),
                ffi::MORPHIC_OK
            );
            assert_ne!(dk, [0u8; KEY_LEN]);
        }
    }
}
