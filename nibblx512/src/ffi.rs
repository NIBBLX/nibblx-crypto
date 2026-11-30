//! C11 Foreign Function Interface (FFI) for NIBBLX-512 v4.0.0 ("Sovereign / Zero-Weakness Edition").
//!
//! Matches `include/nibblx512.h`. Hardened against hostile C callers:
//! - Mandatory 256-bit tag floor (`tag_cap >= 32` / `tag_len == 32`; `Compact128` removed).
//! - Hard DoS cap on `morphic_v4_derive_key`: `1 <= iterations <= 10_000_000`.
//! - Rejects NULL pointers whenever `len > 0` (and for all fixed-size buffers).
//! - Safely ignores NULL or dangling pointers whenever `len == 0`.
//! - Rejects `len > isize::MAX as usize`, address-space wraparound (`ptr.addr().checked_add(len)`),
//!   and payloads exceeding `MAX_CHUNKS * CHUNK_SIZE` before creating any Rust slice.
//! - Uses strict-provenance `ptr.addr()` pairwise overlap detection across every mutable output
//!   buffer and every other active buffer, returning `MORPHIC_ERR_OVERLAP (-3)` on any overlap.

use core::slice;

use crate::ct_ops;
use crate::kdf;
use crate::{
    decrypt_in_place, encrypt_in_place, MorphicError, MorphicTag, Profile, CHUNK_SIZE, KEY_LEN,
    MAX_CHUNKS, NONCE_LEN, TAG_LEN,
};

pub const MORPHIC_OK: i32 = 0;
pub const MORPHIC_ERR_INVALID_PARAM: i32 = -1;
pub const MORPHIC_ERR_AUTH_FAILED: i32 = -2;
pub const MORPHIC_ERR_OVERLAP: i32 = -3;

/// Maximum valid AEAD payload length in bytes (`<= isize::MAX` and `<= MAX_CHUNKS * CHUNK_SIZE`).
const MAX_FFI_BUF_LEN_U64: u64 = (MAX_CHUNKS - 1) * (CHUNK_SIZE as u64);

#[inline(always)]
fn map_err(e: MorphicError) -> i32 {
    match e {
        MorphicError::AuthenticationFailed => MORPHIC_ERR_AUTH_FAILED,
        MorphicError::InvalidParameter | MorphicError::StreamAlreadyFinalized => {
            MORPHIC_ERR_INVALID_PARAM
        }
    }
}

/// Validates pointer non-nullness (when `len > 0`), `len <= isize::MAX`, and non-wrapping address
/// range using strict-provenance `ptr.addr()` (passes `MIRIFLAGS="-Zmiri-strict-provenance"`).
#[inline(always)]
fn validate_range(ptr: *const u8, len: usize) -> Result<Option<(usize, usize)>, i32> {
    if len == 0 {
        return Ok(None);
    }
    if ptr.is_null() || len > (isize::MAX as usize) {
        return Err(MORPHIC_ERR_INVALID_PARAM);
    }
    let start = ptr.addr();
    let end = start.checked_add(len).ok_or(MORPHIC_ERR_INVALID_PARAM)?;
    Ok(Some((start, end)))
}

/// Returns `true` iff two non-empty byte ranges `[s1, e1)` and `[s2, e2)` overlap in memory.
#[inline(always)]
fn ranges_overlap(a: Option<(usize, usize)>, b: Option<(usize, usize)>) -> bool {
    match (a, b) {
        (Some((s1, e1)), Some((s2, e2))) => s1 < e2 && s2 < e1,
        _ => false,
    }
}

/// In-place 2-Pass SIV AEAD encryption via C ABI (mandatory 32-byte tag).
///
/// # Safety
/// Caller must pass valid readable/writable memory for all non-zero-length buffers.
/// NULL pointers, `len > isize::MAX`, address-space wraparound, and overlapping buffers
/// are defensively rejected with negative error codes before any slice is constructed.
#[no_mangle]
pub unsafe extern "C" fn morphic_v4_encrypt_in_place(
    key: *const u8,
    nonce: *const u8,
    ad: *const u8,
    ad_len: usize,
    profile_id: u16,
    buf: *mut u8,
    buf_len: usize,
    tag_out: *mut u8,
    tag_cap: usize,
) -> i32 {
    let profile = match Profile::from_ver_id(profile_id) {
        Some(p) => p,
        None => return MORPHIC_ERR_INVALID_PARAM,
    };
    if tag_cap < TAG_LEN || (buf_len as u64) > MAX_FFI_BUF_LEN_U64 {
        return MORPHIC_ERR_INVALID_PARAM;
    }

    let r_key = match validate_range(key, KEY_LEN) {
        Ok(r) => r,
        Err(e) => return e,
    };
    let r_nonce = match validate_range(nonce, NONCE_LEN) {
        Ok(r) => r,
        Err(e) => return e,
    };
    let r_ad = match validate_range(ad, ad_len) {
        Ok(r) => r,
        Err(e) => return e,
    };
    let r_buf = match validate_range(buf as *const u8, buf_len) {
        Ok(r) => r,
        Err(e) => return e,
    };
    let r_tag = match validate_range(tag_out as *const u8, TAG_LEN) {
        Ok(r) => r,
        Err(e) => return e,
    };

    if ranges_overlap(r_buf, r_tag)
        || ranges_overlap(r_buf, r_key)
        || ranges_overlap(r_buf, r_nonce)
        || ranges_overlap(r_buf, r_ad)
        || ranges_overlap(r_tag, r_key)
        || ranges_overlap(r_tag, r_nonce)
        || ranges_overlap(r_tag, r_ad)
    {
        return MORPHIC_ERR_OVERLAP;
    }

    let (k_ref, n_ref, ad_slice, data_slice, tag_slice) = unsafe {
        let k = &*(key as *const [u8; KEY_LEN]);
        let n = &*(nonce as *const [u8; NONCE_LEN]);
        let a = if ad_len == 0 {
            &[]
        } else {
            slice::from_raw_parts(ad, ad_len)
        };
        let d = if buf_len == 0 {
            &mut []
        } else {
            slice::from_raw_parts_mut(buf, buf_len)
        };
        let t = slice::from_raw_parts_mut(tag_out, TAG_LEN);
        (k, n, a, d, t)
    };

    match encrypt_in_place(k_ref, n_ref, ad_slice, profile, data_slice) {
        Ok(tag) => {
            tag_slice.copy_from_slice(tag.as_bytes());
            MORPHIC_OK
        }
        Err(e) => map_err(e),
    }
}

/// In-place 2-Pass SIV AEAD decryption with strict verify-before-release & volatile wipe on auth failure.
///
/// # Safety
/// Caller must pass valid readable/writable memory for all non-zero-length buffers.
/// NULL pointers, `len > isize::MAX`, address-space wraparound, and overlapping buffers
/// are defensively rejected with negative error codes before any slice is constructed.
#[no_mangle]
pub unsafe extern "C" fn morphic_v4_decrypt_in_place(
    key: *const u8,
    nonce: *const u8,
    ad: *const u8,
    ad_len: usize,
    profile_id: u16,
    buf: *mut u8,
    buf_len: usize,
    tag: *const u8,
    tag_len: usize,
) -> i32 {
    let profile = match Profile::from_ver_id(profile_id) {
        Some(p) => p,
        None => return MORPHIC_ERR_INVALID_PARAM,
    };
    if tag_len != TAG_LEN || (buf_len as u64) > MAX_FFI_BUF_LEN_U64 {
        return MORPHIC_ERR_INVALID_PARAM;
    }

    let r_key = match validate_range(key, KEY_LEN) {
        Ok(r) => r,
        Err(e) => return e,
    };
    let r_nonce = match validate_range(nonce, NONCE_LEN) {
        Ok(r) => r,
        Err(e) => return e,
    };
    let r_ad = match validate_range(ad, ad_len) {
        Ok(r) => r,
        Err(e) => return e,
    };
    let r_buf = match validate_range(buf as *const u8, buf_len) {
        Ok(r) => r,
        Err(e) => return e,
    };
    let r_tag = match validate_range(tag, TAG_LEN) {
        Ok(r) => r,
        Err(e) => return e,
    };

    if ranges_overlap(r_buf, r_tag)
        || ranges_overlap(r_buf, r_key)
        || ranges_overlap(r_buf, r_nonce)
        || ranges_overlap(r_buf, r_ad)
    {
        return MORPHIC_ERR_OVERLAP;
    }

    let (k_ref, n_ref, ad_slice, data_slice, tag_slice) = unsafe {
        let k = &*(key as *const [u8; KEY_LEN]);
        let n = &*(nonce as *const [u8; NONCE_LEN]);
        let a = if ad_len == 0 {
            &[]
        } else {
            slice::from_raw_parts(ad, ad_len)
        };
        let d = if buf_len == 0 {
            &mut []
        } else {
            slice::from_raw_parts_mut(buf, buf_len)
        };
        let t = slice::from_raw_parts(tag, TAG_LEN);
        (k, n, a, d, t)
    };

    let mut t32 = [0u8; TAG_LEN];
    t32.copy_from_slice(tag_slice);
    let expected = MorphicTag::Siv256(t32);
    ct_ops::secure_zeroize_bytes(&mut t32);

    match decrypt_in_place(k_ref, n_ref, ad_slice, profile, data_slice, &expected) {
        Ok(()) => MORPHIC_OK,
        Err(e) => map_err(e),
    }
}

/// Zero-allocation pure NIBBLX-512 $P_{20}$ KDF via C ABI.
///
/// Enforces `1 <= iterations <= 10_000_000` (returning `MORPHIC_ERR_INVALID_PARAM` otherwise).
///
/// # Safety
/// Caller must pass valid readable memory for `password` (when `password_len > 0`) and `salt` (24B),
/// and valid writable memory for `key_out` (32B).
#[no_mangle]
pub unsafe extern "C" fn morphic_v4_derive_key(
    password: *const u8,
    password_len: usize,
    salt: *const u8,
    iterations: u32,
    key_out: *mut u8,
) -> i32 {
    if iterations == 0 || iterations > kdf::MAX_ITERATED_KDF_ITERS {
        return MORPHIC_ERR_INVALID_PARAM;
    }

    let r_pass = match validate_range(password, password_len) {
        Ok(r) => r,
        Err(e) => return e,
    };
    let r_salt = match validate_range(salt, NONCE_LEN) {
        Ok(r) => r,
        Err(e) => return e,
    };
    let r_out = match validate_range(key_out as *const u8, KEY_LEN) {
        Ok(r) => r,
        Err(e) => return e,
    };

    if ranges_overlap(r_out, r_pass) || ranges_overlap(r_out, r_salt) {
        return MORPHIC_ERR_OVERLAP;
    }

    let (pass_slice, salt_ref, out_slice) = unsafe {
        let p = if password_len == 0 {
            &[]
        } else {
            slice::from_raw_parts(password, password_len)
        };
        let s = &*(salt as *const [u8; NONCE_LEN]);
        let o = slice::from_raw_parts_mut(key_out, KEY_LEN);
        (p, s, o)
    };

    match kdf::derive_key_iterated(pass_slice, salt_ref, iterations) {
        Ok(mut key) => {
            out_slice.copy_from_slice(&key);
            ct_ops::secure_zeroize_bytes(&mut key);
            MORPHIC_OK
        }
        Err(e) => map_err(e),
    }
}
