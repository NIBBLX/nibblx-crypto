#![no_main]

use libfuzzer_sys::fuzz_target;
use nibblx512::{constants, ffi, KEY_LEN, NONCE_LEN, TAG_LEN};

fuzz_target!(|data: &[u8]| {
    if data.len() < KEY_LEN + NONCE_LEN + 4 {
        return;
    }
    let key = &data[..KEY_LEN];
    let nonce = &data[KEY_LEN..KEY_LEN + NONCE_LEN];
    let profile_sel = data[KEY_LEN + NONCE_LEN] % 3;
    let profile_id = match profile_sel {
        0 => constants::VER_ENTERPRISE_SIV_256 as u16,
        1 => constants::VER_HIGHSEC_SIV_256 as u16,
        _ => constants::VER_SOVEREIGN_MAX_256 as u16,
    };
    let ad_len = (data[KEY_LEN + NONCE_LEN + 1] as usize)
        .min(data.len() - (KEY_LEN + NONCE_LEN + 2));
    let ad = &data[KEY_LEN + NONCE_LEN + 2..KEY_LEN + NONCE_LEN + 2 + ad_len];
    let pt = &data[KEY_LEN + NONCE_LEN + 2 + ad_len..];

    let mut buf = pt.to_vec();
    let mut tag = [0u8; TAG_LEN];

    unsafe {
        let rc = ffi::morphic_v4_encrypt_in_place(
            key.as_ptr(),
            nonce.as_ptr(),
            if ad.is_empty() { core::ptr::null() } else { ad.as_ptr() },
            ad.len(),
            profile_id,
            if buf.is_empty() { core::ptr::null_mut() } else { buf.as_mut_ptr() },
            buf.len(),
            tag.as_mut_ptr(),
            tag.len(),
        );
        assert_eq!(rc, ffi::MORPHIC_OK);

        let rc = ffi::morphic_v4_decrypt_in_place(
            key.as_ptr(),
            nonce.as_ptr(),
            if ad.is_empty() { core::ptr::null() } else { ad.as_ptr() },
            ad.len(),
            profile_id,
            if buf.is_empty() { core::ptr::null_mut() } else { buf.as_mut_ptr() },
            buf.len(),
            tag.as_ptr(),
            tag.len(),
        );
        assert_eq!(rc, ffi::MORPHIC_OK);
        assert_eq!(buf.as_slice(), pt);
    }
});
