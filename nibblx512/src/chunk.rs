//! Single-chunk (Scalar) and Fused 4-Way Lockstep SIMD (AVX2/NEON) 64 KB 2-Pass Per-Chunk SIV engine.

use crate::backend::{self, scalar};
use crate::constants::{
    CASE_EMPTY, CASE_FULL, CASE_PARTIAL, DOM_AD, DOM_CMT, DOM_SIV_CTR, DOM_SIV_MAC, FLAG_IS_FINAL,
};
use crate::ct_ops;
use crate::state::{MorphicState, SoaState4};
use crate::{MorphicError, MorphicTag, Profile, CHUNK_SIZE, KEY_LEN, MAX_CHUNKS, NONCE_LEN, RATE_BYTES};

/// One-way Davies-Meyer Key-Commitment Context $H_K$ (256-bit) with RAII zeroization.
#[derive(Clone)]
pub struct KeyCommitCtx {
    pub hk: [u64; 4],
}

impl Drop for KeyCommitCtx {
    fn drop(&mut self) {
        ct_ops::secure_zeroize_u64(&mut self.hk);
    }
}

/// Derives one-way Key-Commitment Context $H_K$ via $P_{\text{init}}$ ($P_{20}$ or $P_{32}$) + Key Feed-Forward.
pub fn derive_key_commit_ctx(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    profile: Profile,
) -> KeyCommitCtx {
    let mut k = MorphicState::load_key(key);
    let n = MorphicState::load_nonce(nonce);

    let s0 = (profile.ver_profile_id() << 48) | (DOM_CMT << 40);
    let mut st = MorphicState::new([s0, n[0], n[1], n[2], k[0], k[1], k[2], k[3]]);
    scalar::permute_rounds(&mut st, profile.init_rounds());

    let hk = [
        st.lanes[0] ^ k[0],
        st.lanes[1] ^ k[1],
        st.lanes[2] ^ k[2],
        st.lanes[3] ^ k[3],
    ];
    ct_ops::secure_zeroize_u64(&mut k);
    KeyCommitCtx { hk }
}

/// Computes 256-bit Associated Data (AD) digest bound to $H_K$, Nonce, Profile, and Key.
pub fn compute_ad_digest(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    ctx: &KeyCommitCtx,
    profile: Profile,
    ad: &[u8],
) -> [u64; 4] {
    let mut k = MorphicState::load_key(key);
    let n = MorphicState::load_nonce(nonce);
    let data_r = profile.data_rounds();
    let init_r = profile.init_rounds();

    let domain_word = (DOM_AD << 56) | ((ad.len() as u64) & 0x00FF_FFFF_FFFF_FFFF);
    let mut st = MorphicState::new([
        n[0],
        n[1],
        n[2],
        domain_word,
        ctx.hk[0],
        ctx.hk[1],
        ctx.hk[2],
        ctx.hk[3],
    ]);
    scalar::permute_rounds(&mut st, init_r);
    st.xor_capacity_key(&k);

    if ad.is_empty() {
        st.lanes[7] ^= CASE_EMPTY;
    } else {
        let full_blocks = ad.len() / RATE_BYTES;
        let rem = ad.len() % RATE_BYTES;
        if rem == 0 {
            for b in 0..full_blocks {
                let blk = &ad[b * RATE_BYTES..];
                for i in 0..4 {
                    st.lanes[i] ^= MorphicState::load_le64(&blk[8 * i..]);
                }
                if b + 1 < full_blocks {
                    scalar::permute_rounds(&mut st, data_r);
                }
            }
            st.lanes[6] ^= ad.len() as u64;
            st.lanes[7] ^= CASE_FULL;
        } else {
            for b in 0..full_blocks {
                let blk = &ad[b * RATE_BYTES..];
                for i in 0..4 {
                    st.lanes[i] ^= MorphicState::load_le64(&blk[8 * i..]);
                }
                scalar::permute_rounds(&mut st, data_r);
            }
            let mut pad = [0u8; RATE_BYTES];
            pad[..rem].copy_from_slice(&ad[full_blocks * RATE_BYTES..]);
            pad[rem] = 0x80;
            for i in 0..4 {
                st.lanes[i] ^= MorphicState::load_le64(&pad[8 * i..]);
            }
            ct_ops::secure_zeroize_bytes(&mut pad);
            st.lanes[6] ^= ad.len() as u64;
            st.lanes[7] ^= CASE_PARTIAL;
        }
    }

    st.xor_capacity_key(&k);
    scalar::permute_rounds(&mut st, init_r);

    let digest = [
        st.lanes[0] ^ k[0],
        st.lanes[1] ^ k[1],
        st.lanes[2] ^ k[2],
        st.lanes[3] ^ k[3],
    ];
    ct_ops::secure_zeroize_u64(&mut k);
    digest
}

/// Converts a 32-byte `MorphicTag` into 4 little-endian `u64` lanes.
#[inline(always)]
fn tag_to_words(tag: &MorphicTag) -> [u64; 4] {
    let b = tag.as_array();
    [
        MorphicState::load_le64(&b[0..8]),
        MorphicState::load_le64(&b[8..16]),
        MorphicState::load_le64(&b[16..24]),
        MorphicState::load_le64(&b[24..32]),
    ]
}

/// SIV Pass 1 (Scalar MAC): computes 256-bit CMT-4 `SIV_Tag` over a single chunk (`0..=64 KB`).
pub fn siv_mac_chunk_scalar(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    ctx: &KeyCommitCtx,
    ad_digest: &[u64; 4],
    profile: Profile,
    chunk_index: u64,
    is_final: bool,
    pt: &[u8],
) -> Result<MorphicTag, MorphicError> {
    if pt.len() > CHUNK_SIZE || chunk_index >= MAX_CHUNKS {
        return Err(MorphicError::InvalidParameter);
    }

    let mut k = MorphicState::load_key(key);
    let n = MorphicState::load_nonce(nonce);
    let data_r = profile.data_rounds();
    let init_r = profile.init_rounds();

    let flags = if is_final { FLAG_IS_FINAL } else { 0u64 };
    let domain_word = (DOM_SIV_MAC << 56) | (flags << 48) | (chunk_index & 0x0000_FFFF_FFFF_FFFF);

    let mut st = MorphicState::new([
        n[0],
        n[1],
        n[2],
        domain_word,
        ctx.hk[0],
        ctx.hk[1],
        ctx.hk[2],
        ctx.hk[3],
    ]);
    scalar::permute_rounds(&mut st, init_r);
    st.xor_capacity_key(&k);

    for i in 0..4 {
        st.lanes[i] ^= ad_digest[i];
    }
    scalar::permute_rounds(&mut st, data_r);

    if pt.is_empty() {
        st.lanes[7] ^= CASE_EMPTY;
    } else {
        let full_blocks = pt.len() / RATE_BYTES;
        let rem = pt.len() % RATE_BYTES;
        if rem == 0 {
            for b in 0..full_blocks {
                let blk = &pt[b * RATE_BYTES..];
                for i in 0..4 {
                    st.lanes[i] ^= MorphicState::load_le64(&blk[8 * i..]);
                }
                if b + 1 < full_blocks {
                    scalar::permute_rounds(&mut st, data_r);
                }
            }
            st.lanes[6] ^= pt.len() as u64;
            st.lanes[7] ^= CASE_FULL;
        } else {
            for b in 0..full_blocks {
                let blk = &pt[b * RATE_BYTES..];
                for i in 0..4 {
                    st.lanes[i] ^= MorphicState::load_le64(&blk[8 * i..]);
                }
                scalar::permute_rounds(&mut st, data_r);
            }
            let mut pad = [0u8; RATE_BYTES];
            pad[..rem].copy_from_slice(&pt[full_blocks * RATE_BYTES..]);
            pad[rem] = 0x80;
            for i in 0..4 {
                st.lanes[i] ^= MorphicState::load_le64(&pad[8 * i..]);
            }
            ct_ops::secure_zeroize_bytes(&mut pad);
            st.lanes[6] ^= pt.len() as u64;
            st.lanes[7] ^= CASE_PARTIAL;
        }
    }

    st.xor_capacity_key(&k);
    scalar::permute_rounds(&mut st, init_r);

    let mut tag = [0u8; 32];
    for i in 0..4 {
        MorphicState::store_le64(&mut tag[8 * i..], st.lanes[i] ^ k[i]);
    }
    ct_ops::secure_zeroize_u64(&mut k);
    Ok(MorphicTag::Siv256(tag))
}

/// SIV Pass 2 (Scalar CTR): encrypts or decrypts a single chunk (`0..=64 KB`) in place.
pub fn siv_ctr_chunk_scalar(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    ctx: &KeyCommitCtx,
    siv_tag: &MorphicTag,
    profile: Profile,
    dom_byte: u64,
    chunk_index: u64,
    is_final: bool,
    buf: &mut [u8],
) -> Result<(), MorphicError> {
    if buf.len() > CHUNK_SIZE || chunk_index >= MAX_CHUNKS {
        return Err(MorphicError::InvalidParameter);
    }
    if buf.is_empty() {
        return Ok(());
    }

    let mut k = MorphicState::load_key(key);
    let n = MorphicState::load_nonce(nonce);
    let tw = tag_to_words(siv_tag);
    let data_r = profile.data_rounds();
    let init_r = profile.init_rounds();

    let flags = if is_final { FLAG_IS_FINAL } else { 0u64 };
    let domain_word = (dom_byte << 56) | (flags << 48) | (chunk_index & 0x0000_FFFF_FFFF_FFFF);

    let mut st = MorphicState::new([
        n[0],
        n[1],
        n[2],
        domain_word,
        ctx.hk[0],
        ctx.hk[1],
        ctx.hk[2],
        ctx.hk[3],
    ]);
    scalar::permute_rounds(&mut st, init_r);
    st.xor_capacity_key(&k);
    ct_ops::secure_zeroize_u64(&mut k);

    for i in 0..4 {
        st.lanes[i] ^= tw[i];
    }
    scalar::permute_rounds(&mut st, init_r);

    let full_blocks = buf.len() / RATE_BYTES;
    let rem = buf.len() % RATE_BYTES;

    for b in 0..full_blocks {
        let blk = &mut buf[b * RATE_BYTES..];
        for i in 0..4 {
            let w = MorphicState::load_le64(&blk[8 * i..]);
            MorphicState::store_le64(&mut blk[8 * i..], w ^ st.lanes[i]);
        }
        if b + 1 < full_blocks || rem > 0 {
            scalar::permute_rounds(&mut st, data_r);
        }
    }

    if rem > 0 {
        let mut ks = [0u8; RATE_BYTES];
        for i in 0..4 {
            MorphicState::store_le64(&mut ks[8 * i..], st.lanes[i]);
        }
        let tail = &mut buf[full_blocks * RATE_BYTES..];
        for j in 0..rem {
            tail[j] ^= ks[j];
        }
        ct_ops::secure_zeroize_bytes(&mut ks);
    }

    Ok(())
}

/// Encrypts a single streaming chunk (`0..=64 KB`) in place via 2-Pass Per-Chunk SIV.
pub fn encrypt_chunk(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    ctx: &KeyCommitCtx,
    ad_digest: &[u64; 4],
    profile: Profile,
    chunk_index: u64,
    is_final: bool,
    buf: &mut [u8],
) -> Result<MorphicTag, MorphicError> {
    let tag = siv_mac_chunk_scalar(key, nonce, ctx, ad_digest, profile, chunk_index, is_final, buf)?;
    siv_ctr_chunk_scalar(
        key,
        nonce,
        ctx,
        &tag,
        profile,
        DOM_SIV_CTR,
        chunk_index,
        is_final,
        buf,
    )?;
    Ok(tag)
}

/// Decrypts a single streaming chunk (`0..=64 KB`) in place with strict Verify-Before-Release.
/// On authentication failure, volatile-zeroizes `buf` before returning `AuthenticationFailed`.
pub fn decrypt_chunk(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    ctx: &KeyCommitCtx,
    ad_digest: &[u64; 4],
    profile: Profile,
    chunk_index: u64,
    is_final: bool,
    buf: &mut [u8],
    expected_tag: &MorphicTag,
) -> Result<(), MorphicError> {
    siv_ctr_chunk_scalar(
        key,
        nonce,
        ctx,
        expected_tag,
        profile,
        DOM_SIV_CTR,
        chunk_index,
        is_final,
        buf,
    )?;
    let computed =
        siv_mac_chunk_scalar(key, nonce, ctx, ad_digest, profile, chunk_index, is_final, buf)?;
    if !ct_ops::ct_eq_slice(computed.as_bytes(), expected_tag.as_bytes()) {
        ct_ops::secure_zeroize_bytes(buf);
        return Err(MorphicError::AuthenticationFailed);
    }
    Ok(())
}

fn init_soa4(
    nonce: &[u8; NONCE_LEN],
    ctx: &KeyCommitCtx,
    dom_byte: u64,
    base_chunk_index: u64,
    last_is_final: bool,
) -> SoaState4 {
    let n = MorphicState::load_nonce(nonce);
    let mut soa = SoaState4::zeroed();
    for q in 0..4 {
        let idx = base_chunk_index + (q as u64);
        let flags = if q == 3 && last_is_final {
            FLAG_IS_FINAL
        } else {
            0u64
        };
        let domain_word = (dom_byte << 56) | (flags << 48) | (idx & 0x0000_FFFF_FFFF_FFFF);
        soa.lanes[0][q] = n[0];
        soa.lanes[1][q] = n[1];
        soa.lanes[2][q] = n[2];
        soa.lanes[3][q] = domain_word;
        soa.lanes[4][q] = ctx.hk[0];
        soa.lanes[5][q] = ctx.hk[1];
        soa.lanes[6][q] = ctx.hk[2];
        soa.lanes[7][q] = ctx.hk[3];
    }
    soa
}

/// Fused 4-Way SIMD SIV Pass 1 (MAC) across 4 full 64 KB chunks.
pub fn siv_mac_4_full_chunks_batch(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    ctx: &KeyCommitCtx,
    ad_digest: &[u64; 4],
    profile: Profile,
    base_chunk_index: u64,
    last_is_final: bool,
    chunks: [&[u8]; 4],
) -> Result<[MorphicTag; 4], MorphicError> {
    if chunks.iter().any(|c| c.len() != CHUNK_SIZE) || base_chunk_index + 3 >= MAX_CHUNKS {
        return Err(MorphicError::InvalidParameter);
    }
    let mut k = MorphicState::load_key(key);
    let mut soa = init_soa4(nonce, ctx, DOM_SIV_MAC, base_chunk_index, last_is_final);
    backend::siv_mac_4_full_chunks(&mut soa, chunks, &k, ad_digest, profile);
    ct_ops::secure_zeroize_u64(&mut k);

    let mut out = [MorphicTag::Siv256([0u8; 32]); 4];
    for q in 0..4 {
        let mut t = [0u8; 32];
        for i in 0..4 {
            MorphicState::store_le64(&mut t[8 * i..], soa.lanes[i][q]);
        }
        out[q] = MorphicTag::Siv256(t);
    }
    Ok(out)
}

/// Fused 4-Way SIMD SIV Pass 2 (CTR) across 4 full 64 KB chunks.
pub fn siv_ctr_4_full_chunks_batch(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    ctx: &KeyCommitCtx,
    siv_tags: &[MorphicTag; 4],
    profile: Profile,
    dom_byte: u64,
    base_chunk_index: u64,
    last_is_final: bool,
    chunks: [&mut [u8]; 4],
) -> Result<(), MorphicError> {
    if chunks.iter().any(|c| c.len() != CHUNK_SIZE) || base_chunk_index + 3 >= MAX_CHUNKS {
        return Err(MorphicError::InvalidParameter);
    }
    let mut k = MorphicState::load_key(key);
    let mut soa = init_soa4(nonce, ctx, dom_byte, base_chunk_index, last_is_final);
    let mut tag_words = [
        tag_to_words(&siv_tags[0]),
        tag_to_words(&siv_tags[1]),
        tag_to_words(&siv_tags[2]),
        tag_to_words(&siv_tags[3]),
    ];
    backend::siv_ctr_4_full_chunks(&mut soa, chunks, &k, &tag_words, profile);
    ct_ops::secure_zeroize_u64(&mut k);
    for tw in tag_words.iter_mut() {
        ct_ops::secure_zeroize_u64(tw);
    }
    Ok(())
}

/// Fused 4-Way SIMD 2-Pass Per-Chunk SIV encryption of 4 full 64 KB streaming chunks.
pub fn encrypt_4_full_chunks(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    ctx: &KeyCommitCtx,
    ad_digest: &[u64; 4],
    profile: Profile,
    base_chunk_index: u64,
    last_is_final: bool,
    chunks: [&mut [u8]; 4],
) -> Result<[MorphicTag; 4], MorphicError> {
    let tags = siv_mac_4_full_chunks_batch(
        key,
        nonce,
        ctx,
        ad_digest,
        profile,
        base_chunk_index,
        last_is_final,
        [&*chunks[0], &*chunks[1], &*chunks[2], &*chunks[3]],
    )?;
    siv_ctr_4_full_chunks_batch(
        key,
        nonce,
        ctx,
        &tags,
        profile,
        DOM_SIV_CTR,
        base_chunk_index,
        last_is_final,
        chunks,
    )?;
    Ok(tags)
}

/// Fused 4-Way SIMD 2-Pass Per-Chunk SIV decryption of 4 full 64 KB streaming chunks.
/// On ANY tag mismatch across the 4 chunks, volatile-zeroizes ALL 4 buffers before returning.
pub fn decrypt_4_full_chunks(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    ctx: &KeyCommitCtx,
    ad_digest: &[u64; 4],
    profile: Profile,
    base_chunk_index: u64,
    last_is_final: bool,
    chunks: [&mut [u8]; 4],
    expected_tags: &[MorphicTag; 4],
) -> Result<(), MorphicError> {
    let [c0, c1, c2, c3] = chunks;
    siv_ctr_4_full_chunks_batch(
        key,
        nonce,
        ctx,
        expected_tags,
        profile,
        DOM_SIV_CTR,
        base_chunk_index,
        last_is_final,
        [&mut *c0, &mut *c1, &mut *c2, &mut *c3],
    )?;
    let computed = siv_mac_4_full_chunks_batch(
        key,
        nonce,
        ctx,
        ad_digest,
        profile,
        base_chunk_index,
        last_is_final,
        [&*c0, &*c1, &*c2, &*c3],
    )?;

    let mut any_mismatch = 0u8;
    for q in 0..4 {
        let eq = ct_ops::ct_eq_slice(computed[q].as_bytes(), expected_tags[q].as_bytes());
        any_mismatch |= (!eq) as u8;
    }

    if any_mismatch != 0 {
        ct_ops::secure_zeroize_bytes(c0);
        ct_ops::secure_zeroize_bytes(c1);
        ct_ops::secure_zeroize_bytes(c2);
        ct_ops::secure_zeroize_bytes(c3);
        return Err(MorphicError::AuthenticationFailed);
    }
    Ok(())
}
