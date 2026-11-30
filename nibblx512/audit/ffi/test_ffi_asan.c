/*
 * C11 ASan + UBSan + Alignment Hostile-Caller Driver for NIBBLX-512 v4.0.0 (Sovereign).
 */

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "nibblx512.h"

int main(void) {
    uint8_t key[NIBBLX512_KEY_LEN];
    uint8_t nonce[NIBBLX512_NONCE_LEN];
    for (size_t i = 0; i < NIBBLX512_KEY_LEN; ++i) key[i] = (uint8_t)i;
    for (size_t i = 0; i < NIBBLX512_NONCE_LEN; ++i) nonce[i] = (uint8_t)(0xA0u + i);

    const uint8_t ad[] = "NIBBLX-512-V40-SOVEREIGN";
    const size_t ad_len = sizeof(ad) - 1;

    uint8_t orig[48];
    for (size_t i = 0; i < sizeof(orig); ++i) orig[i] = (uint8_t)(0x30u + i);

    const uint16_t profiles[3] = {
        NIBBLX512_PROFILE_ENTERPRISE_256,
        NIBBLX512_PROFILE_HIGHSEC_256,
        NIBBLX512_PROFILE_SOVEREIGN_256,
    };

    /* 1. Round-trip + tamper-wipe across all 3 mandatory 256-bit SIV profiles */
    for (size_t p = 0; p < 3; ++p) {
        uint8_t buf[48];
        uint8_t tag[NIBBLX512_TAG_LEN];
        memcpy(buf, orig, sizeof(orig));

        int32_t rc = morphic_v4_encrypt_in_place(
            key, nonce, ad, ad_len, profiles[p], buf, sizeof(buf), tag, sizeof(tag)
        );
        assert(rc == MORPHIC_OK);
        assert(memcmp(buf, orig, sizeof(orig)) != 0);

        /* Tamper 1 bit -> must reject & volatile-wipe buf */
        uint8_t bad[48];
        memcpy(bad, buf, sizeof(buf));
        bad[17] ^= 0x01u;
        rc = morphic_v4_decrypt_in_place(
            key, nonce, ad, ad_len, profiles[p], bad, sizeof(bad), tag, sizeof(tag)
        );
        assert(rc == MORPHIC_ERR_AUTH_FAILED);
        for (size_t i = 0; i < sizeof(bad); ++i) assert(bad[i] == 0);

        /* Clean decrypt */
        rc = morphic_v4_decrypt_in_place(
            key, nonce, ad, ad_len, profiles[p], buf, sizeof(buf), tag, sizeof(tag)
        );
        assert(rc == MORPHIC_OK);
        assert(memcmp(buf, orig, sizeof(orig)) == 0);
    }

    /* 2. Reject removed Compact128 (0x0311) & tag_cap < 32 */
    uint8_t buf[32] = {0};
    uint8_t tag[32] = {0};
    assert(morphic_v4_encrypt_in_place(key, nonce, ad, ad_len, 0x0311u, buf, 32, tag, 32) ==
           MORPHIC_ERR_INVALID_PARAM);
    assert(morphic_v4_encrypt_in_place(
               key, nonce, ad, ad_len, NIBBLX512_PROFILE_ENTERPRISE_256, buf, 32, tag, 16) ==
           MORPHIC_ERR_INVALID_PARAM);

    /* 3. Unaligned heap/stack pointers (alignment sanitizer check) */
    uint8_t unaligned[128];
    memset(unaligned, 0xA5, sizeof(unaligned));
    assert(morphic_v4_encrypt_in_place(
               key, nonce, unaligned + 1, 13, NIBBLX512_PROFILE_ENTERPRISE_256,
               unaligned + 19, 31, unaligned + 65, 32) == MORPHIC_OK);
    assert(morphic_v4_decrypt_in_place(
               key, nonce, unaligned + 1, 13, NIBBLX512_PROFILE_ENTERPRISE_256,
               unaligned + 19, 31, unaligned + 65, 32) == MORPHIC_OK);

    /* 4. Overlap detection */
    uint8_t overlap[64] = {0};
    assert(morphic_v4_encrypt_in_place(
               key, nonce, ad, ad_len, NIBBLX512_PROFILE_ENTERPRISE_256,
               overlap, 32, overlap + 16, 32) == MORPHIC_ERR_OVERLAP);

    /* 5. NULL pointers & zero-length safety */
    assert(morphic_v4_encrypt_in_place(
               key, nonce, NULL, 0, NIBBLX512_PROFILE_ENTERPRISE_256,
               NULL, 0, tag, 32) == MORPHIC_OK);
    assert(morphic_v4_decrypt_in_place(
               key, nonce, NULL, 0, NIBBLX512_PROFILE_ENTERPRISE_256,
               NULL, 0, tag, 32) == MORPHIC_OK);
    assert(morphic_v4_encrypt_in_place(
               key, nonce, NULL, 8, NIBBLX512_PROFILE_ENTERPRISE_256,
               buf, 32, tag, 32) == MORPHIC_ERR_INVALID_PARAM);

    /* 6. KDF DoS cap: 0 and > 10_000_000 MUST be rejected */
    uint8_t dk[NIBBLX512_KEY_LEN] = {0};
    assert(morphic_v4_derive_key((const uint8_t *)"pw", 2, nonce, 0, dk) ==
           MORPHIC_ERR_INVALID_PARAM);
    assert(morphic_v4_derive_key((const uint8_t *)"pw", 2, nonce, 10000001u, dk) ==
           MORPHIC_ERR_INVALID_PARAM);
    assert(morphic_v4_derive_key((const uint8_t *)"pw", 2, nonce, 8u, dk) == MORPHIC_OK);

    printf("[PASS] C11 FFI v4.0.0 ASan/UBSan/Alignment hostile-caller suite passed.\n");
    return 0;
}
