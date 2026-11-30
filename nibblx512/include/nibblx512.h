/*
 * NIBBLX-512 v4.0.0 ("Sovereign / Zero-Weakness Edition") — C11 FFI Header
 * Zero-dependency #![no_std] 512-bit bijective ARX-Chi Per-Chunk SIV AEAD & KDF.
 *
 * Mandatory 256-bit tag floor (Compact128 removed). All functions reject NULL
 * pointers (when len > 0), len > PTRDIFF_MAX, address wraparound, and buffer
 * overlap before touching caller memory.
 */

#ifndef NIBBLX512_H
#define NIBBLX512_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NIBBLX512_KEY_LEN                 32u
#define NIBBLX512_NONCE_LEN               24u
#define NIBBLX512_TAG_LEN                 32u
#define NIBBLX512_MAX_KDF_ITERATIONS      10000000u

/* v4.0.0 Sovereign 256-bit SIV Profile IDs */
#define NIBBLX512_PROFILE_ENTERPRISE_256  0x0402u
#define NIBBLX512_PROFILE_HIGHSEC_256     0x0403u
#define NIBBLX512_PROFILE_SOVEREIGN_256   0x0404u

/* Status / Error Codes */
#define MORPHIC_OK                        0
#define MORPHIC_ERR_INVALID_PARAM        -1
#define MORPHIC_ERR_AUTH_FAILED          -2
#define MORPHIC_ERR_OVERLAP              -3

/**
 * In-place 2-Pass SIV AEAD encryption (mandatory 32-byte CMT-4 tag).
 * tag_cap MUST be >= 32.
 */
int32_t morphic_v4_encrypt_in_place(
    const uint8_t *key,
    const uint8_t *nonce,
    const uint8_t *ad,
    size_t ad_len,
    uint16_t profile_id,
    uint8_t *buf,
    size_t buf_len,
    uint8_t *tag_out,
    size_t tag_cap
);

/**
 * In-place 2-Pass SIV AEAD decryption with strict verify-before-release.
 * tag_len MUST be == 32. On auth failure, buf is volatile-zeroized.
 */
int32_t morphic_v4_decrypt_in_place(
    const uint8_t *key,
    const uint8_t *nonce,
    const uint8_t *ad,
    size_t ad_len,
    uint16_t profile_id,
    uint8_t *buf,
    size_t buf_len,
    const uint8_t *tag,
    size_t tag_len
);

/**
 * Zero-allocation pure NIBBLX-512 P20 iterated KDF.
 * iterations MUST satisfy 1 <= iterations <= 10,000,000.
 */
int32_t morphic_v4_derive_key(
    const uint8_t *password,
    size_t password_len,
    const uint8_t *salt,
    uint32_t iterations,
    uint8_t *key_out
);

#ifdef __cplusplus
}
#endif

#endif /* NIBBLX512_H */
