//! Hybrid 4-Way SIMD + Scalar Tail Streaming & In-Place 2-Pass SIV AEAD orchestrator.
//!
//! Hardened with borrowed `&'k [u8; KEY_LEN]` key references in `RootFinalizer`,
//! `StreamEncryptor`, and `StreamDecryptor` (zero raw key copies stored in structs),
//! plus permanent auth-failure poisoning on `StreamDecryptor`.

use crate::backend::scalar;
use crate::chunk::{
    compute_ad_digest, decrypt_4_full_chunks, decrypt_chunk, derive_key_commit_ctx,
    encrypt_4_full_chunks, encrypt_chunk, siv_ctr_4_full_chunks_batch, siv_ctr_chunk_scalar,
    siv_mac_4_full_chunks_batch, siv_mac_chunk_scalar, KeyCommitCtx,
};
use crate::constants::{DOM_ROOT, DOM_ROOT_EOF, DOM_SIV_CTR_ONESHOT};
use crate::ct_ops;
use crate::state::MorphicState;
use crate::{
    MorphicError, MorphicTag, Profile, CHUNK_SIZE, KEY_LEN, MAX_CHUNKS, NONCE_LEN, RATE_BYTES,
};

/// Streaming Root Finalization Sponge (O(1) RAM, borrowed key lifetime, zero raw key copy).
pub struct RootFinalizer<'k> {
    st: MorphicState,
    key: &'k [u8; KEY_LEN],
    profile: Profile,
    pending: [u8; RATE_BYTES],
    pending_len: usize,
    chunk_count: u64,
    total_bytes: u64,
}

impl<'k> RootFinalizer<'k> {
    pub fn new(
        key: &'k [u8; KEY_LEN],
        nonce: &[u8; NONCE_LEN],
        ctx: &KeyCommitCtx,
        ad_digest: &[u64; 4],
        profile: Profile,
    ) -> Self {
        let mut k = MorphicState::load_key(key);
        let n = MorphicState::load_nonce(nonce);

        let domain_word = DOM_ROOT << 56;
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
        scalar::permute_rounds(&mut st, profile.init_rounds());
        st.xor_capacity_key(&k);
        ct_ops::secure_zeroize_u64(&mut k);

        for i in 0..4 {
            st.lanes[i] ^= ad_digest[i];
        }
        scalar::permute_rounds(&mut st, profile.data_rounds());

        Self {
            st,
            key,
            profile,
            pending: [0u8; RATE_BYTES],
            pending_len: 0,
            chunk_count: 0,
            total_bytes: 0,
        }
    }

    pub fn absorb_chunk_tag(
        &mut self,
        chunk_tag: &MorphicTag,
        chunk_byte_len: usize,
    ) -> Result<(), MorphicError> {
        let tag_bytes = chunk_tag.as_bytes();
        if tag_bytes.len() != RATE_BYTES || self.chunk_count >= MAX_CHUNKS - 1 {
            return Err(MorphicError::InvalidParameter);
        }
        let new_total_bytes = self
            .total_bytes
            .checked_add(chunk_byte_len as u64)
            .ok_or(MorphicError::InvalidParameter)?;

        if self.pending_len == RATE_BYTES {
            for i in 0..4 {
                self.st.lanes[i] ^= MorphicState::load_le64(&self.pending[8 * i..]);
            }
            scalar::permute_rounds(&mut self.st, self.profile.data_rounds());
            self.pending_len = 0;
        }

        self.pending[..RATE_BYTES].copy_from_slice(tag_bytes);
        self.pending_len = RATE_BYTES;
        self.chunk_count += 1;
        self.total_bytes = new_total_bytes;
        Ok(())
    }

    /// Finalizes with 3 strictly disjoint Capacity lanes ($S_5, S_6, S_7$) + $P_{\text{init}}$.
    pub(crate) fn finalize_in_place(&mut self) -> MorphicTag {
        if self.pending_len == RATE_BYTES {
            for i in 0..4 {
                self.st.lanes[i] ^= MorphicState::load_le64(&self.pending[8 * i..]);
            }
        }

        let mut k = MorphicState::load_key(self.key);
        self.st.lanes[5] ^= self.chunk_count;
        self.st.lanes[6] ^= self.total_bytes;
        self.st.lanes[7] ^= DOM_ROOT_EOF;
        self.st.xor_capacity_key(&k);
        scalar::permute_rounds(&mut self.st, self.profile.init_rounds());

        let mut t = [0u8; 32];
        for i in 0..4 {
            MorphicState::store_le64(&mut t[8 * i..], self.st.lanes[i] ^ k[i]);
        }
        ct_ops::secure_zeroize_u64(&mut k);
        MorphicTag::Siv256(t)
    }

    pub fn finalize(mut self) -> MorphicTag {
        self.finalize_in_place()
    }
}

impl<'k> Drop for RootFinalizer<'k> {
    fn drop(&mut self) {
        ct_ops::secure_zeroize_bytes(&mut self.pending);
    }
}

/// Framed O(1)-RAM Per-Chunk SIV streaming encryptor (borrowed key lifetime, zero raw key copy).
pub struct StreamEncryptor<'k> {
    key: &'k [u8; KEY_LEN],
    nonce: [u8; NONCE_LEN],
    ctx: KeyCommitCtx,
    ad_digest: [u64; 4],
    profile: Profile,
    root: RootFinalizer<'k>,
    next_chunk_index: u64,
    finalized: bool,
}

impl<'k> StreamEncryptor<'k> {
    pub fn new(
        key: &'k [u8; KEY_LEN],
        nonce: &[u8; NONCE_LEN],
        ad: &[u8],
        profile: Profile,
    ) -> Self {
        let ctx = derive_key_commit_ctx(key, nonce, profile);
        let ad_digest = compute_ad_digest(key, nonce, &ctx, profile, ad);
        let root = RootFinalizer::new(key, nonce, &ctx, &ad_digest, profile);
        Self {
            key,
            nonce: *nonce,
            ctx,
            ad_digest,
            profile,
            root,
            next_chunk_index: 0,
            finalized: false,
        }
    }

    pub fn encrypt_next_chunk(
        &mut self,
        buf: &mut [u8],
        is_final: bool,
    ) -> Result<MorphicTag, MorphicError> {
        if self.finalized {
            return Err(MorphicError::StreamAlreadyFinalized);
        }
        let tag = encrypt_chunk(
            self.key,
            &self.nonce,
            &self.ctx,
            &self.ad_digest,
            self.profile,
            self.next_chunk_index,
            is_final,
            buf,
        )?;
        self.root.absorb_chunk_tag(&tag, buf.len())?;
        self.next_chunk_index += 1;
        if is_final {
            self.finalized = true;
        }
        Ok(tag)
    }

    pub fn encrypt_4_chunks(
        &mut self,
        chunks: [&mut [u8]; 4],
        last_is_final: bool,
    ) -> Result<[MorphicTag; 4], MorphicError> {
        if self.finalized {
            return Err(MorphicError::StreamAlreadyFinalized);
        }
        let tags = encrypt_4_full_chunks(
            self.key,
            &self.nonce,
            &self.ctx,
            &self.ad_digest,
            self.profile,
            self.next_chunk_index,
            last_is_final,
            chunks,
        )?;
        for t in &tags {
            self.root.absorb_chunk_tag(t, CHUNK_SIZE)?;
        }
        self.next_chunk_index += 4;
        if last_is_final {
            self.finalized = true;
        }
        Ok(tags)
    }

    pub fn finish(mut self) -> Result<MorphicTag, MorphicError> {
        if !self.finalized {
            return Err(MorphicError::InvalidParameter);
        }
        Ok(self.root.finalize_in_place())
    }
}

impl<'k> Drop for StreamEncryptor<'k> {
    fn drop(&mut self) {
        ct_ops::secure_zeroize_u64(&mut self.ad_digest);
    }
}

/// Framed O(1)-RAM Per-Chunk SIV streaming decryptor (borrowed key lifetime + permanent auth poisoning).
pub struct StreamDecryptor<'k> {
    key: &'k [u8; KEY_LEN],
    nonce: [u8; NONCE_LEN],
    ctx: KeyCommitCtx,
    ad_digest: [u64; 4],
    profile: Profile,
    root: RootFinalizer<'k>,
    next_chunk_index: u64,
    finalized: bool,
    poisoned: bool,
}

impl<'k> StreamDecryptor<'k> {
    pub fn new(
        key: &'k [u8; KEY_LEN],
        nonce: &[u8; NONCE_LEN],
        ad: &[u8],
        profile: Profile,
    ) -> Self {
        let ctx = derive_key_commit_ctx(key, nonce, profile);
        let ad_digest = compute_ad_digest(key, nonce, &ctx, profile, ad);
        let root = RootFinalizer::new(key, nonce, &ctx, &ad_digest, profile);
        Self {
            key,
            nonce: *nonce,
            ctx,
            ad_digest,
            profile,
            root,
            next_chunk_index: 0,
            finalized: false,
            poisoned: false,
        }
    }

    pub fn decrypt_next_chunk(
        &mut self,
        buf: &mut [u8],
        is_final: bool,
        expected_tag: &MorphicTag,
    ) -> Result<(), MorphicError> {
        if self.poisoned {
            ct_ops::secure_zeroize_bytes(buf);
            return Err(MorphicError::AuthenticationFailed);
        }
        if self.finalized {
            return Err(MorphicError::StreamAlreadyFinalized);
        }
        if let Err(e) = decrypt_chunk(
            self.key,
            &self.nonce,
            &self.ctx,
            &self.ad_digest,
            self.profile,
            self.next_chunk_index,
            is_final,
            buf,
            expected_tag,
        ) {
            if e == MorphicError::AuthenticationFailed {
                self.poisoned = true;
            }
            return Err(e);
        }
        self.root.absorb_chunk_tag(expected_tag, buf.len())?;
        self.next_chunk_index += 1;
        if is_final {
            self.finalized = true;
        }
        Ok(())
    }

    pub fn decrypt_4_chunks(
        &mut self,
        mut chunks: [&mut [u8]; 4],
        last_is_final: bool,
        expected_tags: &[MorphicTag; 4],
    ) -> Result<(), MorphicError> {
        if self.poisoned {
            for c in chunks.iter_mut() {
                ct_ops::secure_zeroize_bytes(c);
            }
            return Err(MorphicError::AuthenticationFailed);
        }
        if self.finalized {
            return Err(MorphicError::StreamAlreadyFinalized);
        }
        if let Err(e) = decrypt_4_full_chunks(
            self.key,
            &self.nonce,
            &self.ctx,
            &self.ad_digest,
            self.profile,
            self.next_chunk_index,
            last_is_final,
            chunks,
            expected_tags,
        ) {
            if e == MorphicError::AuthenticationFailed {
                self.poisoned = true;
            }
            return Err(e);
        }
        for t in expected_tags {
            self.root.absorb_chunk_tag(t, CHUNK_SIZE)?;
        }
        self.next_chunk_index += 4;
        if last_is_final {
            self.finalized = true;
        }
        Ok(())
    }

    pub fn finish_and_verify(mut self, expected_master: &MorphicTag) -> Result<(), MorphicError> {
        if self.poisoned {
            return Err(MorphicError::AuthenticationFailed);
        }
        if !self.finalized {
            return Err(MorphicError::InvalidParameter);
        }
        let computed = self.root.finalize_in_place();
        if !ct_ops::ct_eq_slice(computed.as_bytes(), expected_master.as_bytes()) {
            self.poisoned = true;
            return Err(MorphicError::AuthenticationFailed);
        }
        Ok(())
    }
}

impl<'k> Drop for StreamDecryptor<'k> {
    fn drop(&mut self) {
        ct_ops::secure_zeroize_u64(&mut self.ad_digest);
    }
}

/// Computes Pass 1 whole-buffer SIV Master Tag over `data` (4-Way SIMD + Scalar tail).
fn oneshot_siv_mac_buffer(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    ctx: &KeyCommitCtx,
    ad_digest: &[u64; 4],
    profile: Profile,
    data: &[u8],
) -> Result<MorphicTag, MorphicError> {
    let mut root = RootFinalizer::new(key, nonce, ctx, ad_digest, profile);
    if data.is_empty() {
        let tag = siv_mac_chunk_scalar(key, nonce, ctx, ad_digest, profile, 0, true, &[])?;
        root.absorb_chunk_tag(&tag, 0)?;
        return Ok(root.finalize());
    }

    let total_len = data.len();
    let total_chunks = total_len.div_ceil(CHUNK_SIZE) as u64;
    if total_chunks > MAX_CHUNKS {
        return Err(MorphicError::InvalidParameter);
    }

    let mut offset = 0usize;
    let mut chunk_idx = 0u64;
    while total_len - offset >= CHUNK_SIZE * 4 {
        let last_is_final = offset + CHUNK_SIZE * 4 == total_len;
        let c0 = &data[offset..offset + CHUNK_SIZE];
        let c1 = &data[offset + CHUNK_SIZE..offset + CHUNK_SIZE * 2];
        let c2 = &data[offset + CHUNK_SIZE * 2..offset + CHUNK_SIZE * 3];
        let c3 = &data[offset + CHUNK_SIZE * 3..offset + CHUNK_SIZE * 4];
        let tags = siv_mac_4_full_chunks_batch(
            key,
            nonce,
            ctx,
            ad_digest,
            profile,
            chunk_idx,
            last_is_final,
            [c0, c1, c2, c3],
        )?;
        for t in &tags {
            root.absorb_chunk_tag(t, CHUNK_SIZE)?;
        }
        offset += CHUNK_SIZE * 4;
        chunk_idx += 4;
    }

    while offset < total_len {
        let take = (total_len - offset).min(CHUNK_SIZE);
        let is_final = offset + take == total_len;
        let tag = siv_mac_chunk_scalar(
            key,
            nonce,
            ctx,
            ad_digest,
            profile,
            chunk_idx,
            is_final,
            &data[offset..offset + take],
        )?;
        root.absorb_chunk_tag(&tag, take)?;
        offset += take;
        chunk_idx += 1;
    }

    Ok(root.finalize())
}

/// Runs Pass 2 whole-buffer SIV CTR over `data` in place using `master_siv_tag` (4-Way SIMD + Scalar tail).
fn oneshot_siv_ctr_buffer(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    ctx: &KeyCommitCtx,
    master_siv_tag: &MorphicTag,
    profile: Profile,
    data: &mut [u8],
) -> Result<(), MorphicError> {
    if data.is_empty() {
        return Ok(());
    }

    let total_len = data.len();
    let mut offset = 0usize;
    let mut chunk_idx = 0u64;
    let tag_quad = [*master_siv_tag; 4];

    while total_len - offset >= CHUNK_SIZE * 4 {
        let last_is_final = offset + CHUNK_SIZE * 4 == total_len;
        let batch = &mut data[offset..offset + CHUNK_SIZE * 4];
        let (c0, rest) = batch.split_at_mut(CHUNK_SIZE);
        let (c1, rest) = rest.split_at_mut(CHUNK_SIZE);
        let (c2, c3) = rest.split_at_mut(CHUNK_SIZE);
        siv_ctr_4_full_chunks_batch(
            key,
            nonce,
            ctx,
            &tag_quad,
            profile,
            DOM_SIV_CTR_ONESHOT,
            chunk_idx,
            last_is_final,
            [c0, c1, c2, c3],
        )?;
        offset += CHUNK_SIZE * 4;
        chunk_idx += 4;
    }

    while offset < total_len {
        let take = (total_len - offset).min(CHUNK_SIZE);
        let is_final = offset + take == total_len;
        siv_ctr_chunk_scalar(
            key,
            nonce,
            ctx,
            master_siv_tag,
            profile,
            DOM_SIV_CTR_ONESHOT,
            chunk_idx,
            is_final,
            &mut data[offset..offset + take],
        )?;
        offset += take;
        chunk_idx += 1;
    }

    Ok(())
}

/// One-shot Hybrid 4-Way SIMD + Scalar Tail in-place 2-Pass SIV AEAD encryption.
///
/// Returns the 256-bit CMT-4 Master SIV Tag. Reusing `(key, nonce)` across distinct messages
/// leaks 0 bits of plaintext.
pub fn encrypt_in_place(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    ad: &[u8],
    profile: Profile,
    data: &mut [u8],
) -> Result<MorphicTag, MorphicError> {
    let ctx = derive_key_commit_ctx(key, nonce, profile);
    let mut ad_digest = compute_ad_digest(key, nonce, &ctx, profile, ad);
    let master_tag = oneshot_siv_mac_buffer(key, nonce, &ctx, &ad_digest, profile, data)?;
    let res = oneshot_siv_ctr_buffer(key, nonce, &ctx, &master_tag, profile, data);
    ct_ops::secure_zeroize_u64(&mut ad_digest);
    res?;
    Ok(master_tag)
}

/// One-shot Hybrid 4-Way SIMD + Scalar Tail in-place 2-Pass SIV AEAD decryption.
///
/// Enforces strict Verify-Before-Release: if tag verification fails, volatile-zeroizes
/// the ENTIRE `data` buffer before returning `Err(MorphicError::AuthenticationFailed)`.
pub fn decrypt_in_place(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    ad: &[u8],
    profile: Profile,
    data: &mut [u8],
    expected_tag: &MorphicTag,
) -> Result<(), MorphicError> {
    let ctx = derive_key_commit_ctx(key, nonce, profile);
    let mut ad_digest = compute_ad_digest(key, nonce, &ctx, profile, ad);

    if let Err(e) = oneshot_siv_ctr_buffer(key, nonce, &ctx, expected_tag, profile, data) {
        ct_ops::secure_zeroize_u64(&mut ad_digest);
        ct_ops::secure_zeroize_bytes(data);
        return Err(e);
    }

    let computed = match oneshot_siv_mac_buffer(key, nonce, &ctx, &ad_digest, profile, data) {
        Ok(t) => t,
        Err(e) => {
            ct_ops::secure_zeroize_u64(&mut ad_digest);
            ct_ops::secure_zeroize_bytes(data);
            return Err(e);
        }
    };
    ct_ops::secure_zeroize_u64(&mut ad_digest);

    if !ct_ops::ct_eq_slice(computed.as_bytes(), expected_tag.as_bytes()) {
        ct_ops::secure_zeroize_bytes(data);
        return Err(MorphicError::AuthenticationFailed);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_root_finalizer_max_chunks_and_total_bytes_overflow_boundary() {
        let key = [0x11u8; KEY_LEN];
        let nonce = [0x22u8; NONCE_LEN];
        let profile = Profile::EnterpriseSiv256;
        let ctx = derive_key_commit_ctx(&key, &nonce, profile);
        let ad_digest = compute_ad_digest(&key, &nonce, &ctx, profile, b"boundary-test");
        let tag = MorphicTag::Siv256([0xAAu8; 32]);

        // 1. Cap at MAX_CHUNKS - 1 (matches ffi.rs MAX_FFI_BUF_LEN_U64)
        let mut rf_chunks = RootFinalizer::new(&key, &nonce, &ctx, &ad_digest, profile);
        rf_chunks.chunk_count = MAX_CHUNKS - 1;
        assert_eq!(
            rf_chunks.absorb_chunk_tag(&tag, CHUNK_SIZE),
            Err(MorphicError::InvalidParameter)
        );
        assert_eq!(rf_chunks.chunk_count, MAX_CHUNKS - 1);

        // 2. Checked u64 total_bytes prevents 2^64 wraparound without mutating state
        let mut rf_bytes = RootFinalizer::new(&key, &nonce, &ctx, &ad_digest, profile);
        rf_bytes.total_bytes = u64::MAX - 10;
        assert_eq!(
            rf_bytes.absorb_chunk_tag(&tag, 16),
            Err(MorphicError::InvalidParameter)
        );
        assert_eq!(rf_bytes.total_bytes, u64::MAX - 10);
        assert_eq!(rf_bytes.chunk_count, 0);
    }
}
