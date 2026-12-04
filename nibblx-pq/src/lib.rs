//! # `nibblx-pq` — Post-Quantum Network & Key-Exchange Layer for NIBBLX-512 v4.0.1
//!
//! Pure `#![no_std]`, zero-dependency, `#![deny(unsafe_code)]` sibling crate providing:
//! - FIPS 202 `SHA3-256`, `SHA3-512`, `SHAKE128`, `SHAKE256` (`sha3.rs`)
//! - 0-branch, 0-division Montgomery/Barrett NTT and exact `Compress_d` / `Decompress_d` (`ntt.rs`)
//! - NIST FIPS 203 ML-KEM-1024 (`mlkem1024.rs`) with modulus check and $\text{FO}^\perp$ implicit rejection
//! - `mmCipher`-style shared-$\rho_{\text{grp}}$ multi-recipient batching (`batch.rs`)
//! - 1-RTT / 2-RTT Mode A (ephemeral) & Mode B (256-bit PSK) handshake (`handshake.rs`)

#![no_std]
#![deny(unsafe_code)]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

#[cfg(any(test, feature = "std"))]
extern crate std;

#[cfg(feature = "audit")]
pub mod audit_symbols;
pub mod batch;
pub mod constants;
pub mod handshake;
pub mod mlkem1024;
pub mod ntt;
pub mod sha3;

use core::fmt;

/// Error type for `nibblx-pq` operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PqError {
    InvalidParameter,
    InvalidPublicKey,
    InvalidSecretKey,
    InvalidPacket,
    PolicyViolation,
    AuthenticationFailed,
    RekeyRequired,
}

impl fmt::Display for PqError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PqError::InvalidParameter => write!(f, "invalid parameter"),
            PqError::InvalidPublicKey => {
                write!(f, "invalid ML-KEM encapsulation key (modulus check failed)")
            }
            PqError::InvalidSecretKey => {
                write!(f, "invalid ML-KEM decapsulation key (FIPS 203 7.3 hash check failed)")
            }
            PqError::InvalidPacket => write!(f, "malformed handshake packet"),
            PqError::PolicyViolation => {
                write!(f, "handshake policy violation (PSK, 2-RTT, or profile downgrade rejected)")
            }
            PqError::AuthenticationFailed => write!(f, "handshake confirmation MAC failed"),
            PqError::RekeyRequired => {
                write!(f, "record sequence counter exhausted at u64::MAX; rekey required")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nibblx512::{decrypt_in_place, encrypt_in_place, Profile};

    fn hex_to_32(s: &str) -> [u8; 32] {
        let b = s.as_bytes();
        assert_eq!(b.len(), 64);
        let mut out = [0u8; 32];
        for i in 0..32 {
            let hi = (b[2 * i] as char).to_digit(16).unwrap() as u8;
            let lo = (b[2 * i + 1] as char).to_digit(16).unwrap() as u8;
            out[i] = (hi << 4) | lo;
        }
        out
    }

    #[test]
    fn test_exhaustive_compress_decompress_montgomery_barrett() {
        // 1. Exhaustive Compress_d across ALL x in [0, 3328] and d in {1, 4, 5, 10, 11}
        let step_x = if cfg!(miri) { 17usize } else { 1usize };
        let check_compress = |x: u16, d: u32, got: u16| {
            let exact = (((2u64 * ((x as u64) << d) + 3329) / 6658) as u16) & ((1u16 << d) - 1);
            assert_eq!(got, exact, "Compress_{}({}) mismatch", d, x);
        };
        // Always check the exact counterexample x = 2497, d = 1
        check_compress(2497, 1, ntt::compress_d::<1>(2497));
        for x in (0u16..3329).step_by(step_x) {
            check_compress(x, 1, ntt::compress_d::<1>(x));
            check_compress(x, 4, ntt::compress_d::<4>(x));
            check_compress(x, 5, ntt::compress_d::<5>(x));
            check_compress(x, 10, ntt::compress_d::<10>(x));
            check_compress(x, 11, ntt::compress_d::<11>(x));
        }

        // 2. Exhaustive Decompress_d for d in {1, 5, 11}
        for y in 0u16..2 {
            assert_eq!(
                ntt::decompress_d::<1>(y) as u32,
                (2 * 3329 * (y as u32) + 2) >> 2
            );
        }
        for y in 0u16..32 {
            assert_eq!(
                ntt::decompress_d::<5>(y) as u32,
                (2 * 3329 * (y as u32) + 32) >> 6
            );
        }
        let step_y = if cfg!(miri) { 13usize } else { 1usize };
        for y in (0u16..2048).step_by(step_y) {
            assert_eq!(
                ntt::decompress_d::<11>(y) as u32,
                (2 * 3329 * (y as u32) + 2048) >> 12
            );
        }

        // 3. Exhaustive Barrett across all 65,536 i16 inputs (or critical boundaries + strided under Miri)
        let check_barrett = |a: i16| {
            let r = ntt::barrett_reduce(a);
            assert!((-1664..=1664).contains(&r), "Barrett out of range: {}", r);
            assert_eq!(((r as i32) - (a as i32)).rem_euclid(3329), 0);
            let c = ntt::to_canonical(a);
            assert!(c < 3329);
            assert_eq!(((c as i32) - (a as i32)).rem_euclid(3329), 0);
        };
        if cfg!(miri) {
            for a in i16::MIN..=-32700 {
                check_barrett(a);
            }
            for a in (-3329i16..=3329).step_by(67) {
                check_barrett(a);
            }
            for a in 32700..=i16::MAX {
                check_barrett(a);
            }
            for raw in (0u32..65536).step_by(509) {
                check_barrett(raw as i16);
            }
        } else {
            for raw in 0u32..65536 {
                check_barrett(raw as i16);
            }
        }

        // 4. Montgomery boundary & sample verification
        let check_mont = |a: i32| {
            let r = ntt::montgomery_reduce(a);
            assert!((-3328..=3328).contains(&r));
            assert_eq!(((r as i64) * 65536 - (a as i64)).rem_euclid(3329), 0);
        };
        for &a in &[
            -3329 * 32768,
            -3329 * 32768 + 1,
            -3329 * 3329,
            -1,
            0,
            1,
            3329 * 3329,
            3329 * 32767,
        ] {
            check_mont(a);
        }
        for offset in 0..=64 {
            check_mont(-3329 * 3329 + offset);
            check_mont(3329 * 3329 - offset);
        }
    }

    #[test]
    fn test_fips203_mlkem1024_kat_and_implicit_rejection() {
        let mut d = [0u8; 32];
        let mut z = [0u8; 32];
        let mut m = [0u8; 32];
        for i in 0..32 {
            d[i] = i as u8;
            z[i] = (32 + i) as u8;
            m[i] = (64 + i) as u8;
        }

        let (ek, dk) = mlkem1024::keygen_deterministic(&d, &z);
        let (ss, ct) = mlkem1024::encaps_deterministic(&ek, &m).unwrap();
        let ss2 = mlkem1024::decaps(&dk, &ct);
        assert_eq!(ss.as_bytes(), ss2.as_bytes());

        // Verify exact Python/FIPS 203 KAT digests
        assert_eq!(
            sha3::sha3_256(&[ek.as_bytes()]),
            hex_to_32("61349E5C131A7E116A0463861D7D18663C5627C38C7147DDAADFD48ACD7A4535")
        );
        assert_eq!(
            sha3::sha3_256(&[dk.as_bytes()]),
            hex_to_32("F0DB5D938027FCD9BAD87847D52C14CF0C4ABCF0703B749793F212111FFB303B")
        );
        assert_eq!(
            sha3::sha3_256(&[&ct]),
            hex_to_32("C1579FA02C614F3762B2A799B51E41CEBB8F820F34FA736AF02C56DE2460CE3C")
        );
        assert_eq!(
            ss.as_bytes(),
            &hex_to_32("0AD8D1EA1B8DD788979B4379581218DF9321BDCE5567ECA42AE6BE7D395F1A54")
        );

        // Tampered ciphertext -> constant-time implicit rejection matches J(z || bad_ct)
        let mut bad_ct = ct;
        bad_ct[0] ^= 0x01;
        let ss_bad = mlkem1024::decaps(&dk, &bad_ct);
        assert_ne!(ss_bad.as_bytes(), ss.as_bytes());
        assert_eq!(
            ss_bad.as_bytes(),
            &hex_to_32("8F2C880890996C587AA500CF8B6DA03372DE706A9F96075744BB0956EA6FBAAC")
        );

        // Mandatory FIPS 203 encapsulation key modulus check: coeff = 3329 (0xD01) MUST be rejected
        let mut bad_ek = *ek.as_bytes();
        bad_ek[0] = 0x01;
        bad_ek[1] = (bad_ek[1] & 0xF0) | 0x0D;
        assert_eq!(
            mlkem1024::EncapsulationKey::from_bytes(bad_ek).err(),
            Some(PqError::InvalidPublicKey)
        );

        // Mandatory FIPS 203 Section 7.3 DecapsulationKey::from_bytes consistency check
        assert!(mlkem1024::DecapsulationKey::from_bytes(*dk.as_bytes()).is_ok());
        let mut bad_dk_hash = *dk.as_bytes();
        bad_dk_hash[3104] ^= 0x01; // corrupt embedded H(ek)
        assert_eq!(
            mlkem1024::DecapsulationKey::from_bytes(bad_dk_hash).err(),
            Some(PqError::InvalidSecretKey)
        );
        let mut bad_dk_mod = *dk.as_bytes();
        bad_dk_mod[1536] = 0x01;
        bad_dk_mod[1537] = (bad_dk_mod[1537] & 0xF0) | 0x0D; // embedded ek coeff = 3329
        assert_eq!(
            mlkem1024::DecapsulationKey::from_bytes(bad_dk_mod).err(),
            Some(PqError::InvalidPublicKey)
        );
    }

    #[test]
    fn test_mmcipher_batch_multi_recipient_roundtrip_and_tamper() {
        let rho_grp = [0x99u8; 32];
        let (ek0, dk0) = batch::batch_keygen_deterministic(&rho_grp, &[0x01; 32], &[0x11; 32]);
        let (ek1, dk1) = batch::batch_keygen_deterministic(&rho_grp, &[0x02; 32], &[0x22; 32]);

        if cfg!(miri) {
            let recipients = [ek0, ek1];
                        let mut c2_list = [[0u8; batch::BATCH_C2_LEN]; 2];
            let (ss_tx, c1) =
                batch::batch_encaps_deterministic(&rho_grp, &recipients, &[0x5A; 32], &mut c2_list)
                    .unwrap();
            assert_eq!(c1.len() + 2 * batch::BATCH_C2_LEN, 1728);
            for (idx, dk) in [&dk0, &dk1].iter().enumerate() {
                let ss_rx = batch::batch_decaps(dk, &recipients, idx as u32, &c1, &c2_list).unwrap();
                assert_eq!(ss_rx.as_bytes(), ss_tx.as_bytes());
            }
            // Group partitioning regression: flip 1 bit in c2[1] -> BOTH recipient 0 and 1 reject ss_tx & disagree
            let mut bad_c2_list = c2_list;
            bad_c2_list[1][7] ^= 0x80;
            let ss_r0_bad = batch::batch_decaps(&dk0, &recipients, 0, &c1, &bad_c2_list).unwrap();
            let ss_r1_bad = batch::batch_decaps(&dk1, &recipients, 1, &c1, &bad_c2_list).unwrap();
            assert_ne!(ss_r0_bad.as_bytes(), ss_tx.as_bytes());
            assert_ne!(ss_r1_bad.as_bytes(), ss_tx.as_bytes());
            assert_ne!(ss_r0_bad.as_bytes(), ss_r1_bad.as_bytes());
            return;
        }

        let (ek2, dk2) = batch::batch_keygen_deterministic(&rho_grp, &[0x03; 32], &[0x33; 32]);
        let (ek3, dk3) = batch::batch_keygen_deterministic(&rho_grp, &[0x04; 32], &[0x44; 32]);

        let recipients = [ek0, ek1, ek2, ek3];
                let mut c2_list = [[0u8; batch::BATCH_C2_LEN]; 4];
        let (ss_tx, c1) =
            batch::batch_encaps_deterministic(&rho_grp, &recipients, &[0x5A; 32], &mut c2_list)
                .unwrap();

        // Total bandwidth = 1408 + 160*4 = 2048 B (vs 6272 B naive = 3.06x smaller)
        assert_eq!(c1.len() + 4 * batch::BATCH_C2_LEN, 2048);

        for (idx, dk) in [&dk0, &dk1, &dk2, &dk3].iter().enumerate() {
            let ss_rx = batch::batch_decaps(dk, &recipients, idx as u32, &c1, &c2_list).unwrap();
            assert_eq!(ss_rx.as_bytes(), ss_tx.as_bytes());
        }

        // Group partitioning regression: flip 1 bit in c2[1] -> BOTH recipient 0 and 1 fail key agreement cleanly
        let mut bad_c2_list = c2_list;
        bad_c2_list[1][7] ^= 0x80;
        let ss_r0_bad = batch::batch_decaps(&dk0, &recipients, 0, &c1, &bad_c2_list).unwrap();
        let ss_r1_bad = batch::batch_decaps(&dk1, &recipients, 1, &c1, &bad_c2_list).unwrap();
        assert_ne!(ss_r0_bad.as_bytes(), ss_tx.as_bytes());
        assert_ne!(ss_r1_bad.as_bytes(), ss_tx.as_bytes());
        assert_ne!(ss_r0_bad.as_bytes(), ss_r1_bad.as_bytes());

        // Mismatched dk vs recipients[idx] MUST be rejected immediately
        assert_eq!(
            batch::batch_decaps(&dk0, &recipients, 1, &c1, &c2_list).err(),
            Some(PqError::InvalidPublicKey)
        );

        // Duplicate recipient keys MUST be rejected in both encaps and decaps
        let dup_recipients = [recipients[0].clone(), recipients[0].clone()];
        let mut dup_c2 = [[0u8; batch::BATCH_C2_LEN]; 2];
        assert_eq!(
            batch::batch_encaps_deterministic(&rho_grp, &dup_recipients, &[0x5A; 32], &mut dup_c2)
                .err(),
            Some(PqError::InvalidParameter)
        );
        assert_eq!(
            batch::batch_decaps(&dk0, &dup_recipients, 0, &c1, &dup_c2).err(),
            Some(PqError::InvalidParameter)
        );
    }

    #[test]
    fn test_handshake_mode_a_ephemeral_and_mode_b_psk_and_downgrade_lock() {
        // 1. Mode A (Ephemeral, 2-RTT) + live NIBBLX-512 v4.0.1 SIV record encryption
        let c_cfg = handshake::HandshakeConfig::ephemeral(Profile::EnterpriseSiv256, true);
        let s_cfg = handshake::HandshakeConfig::ephemeral(Profile::EnterpriseSiv256, true);

        let (c_state, ch) = handshake::client_init_deterministic(
            c_cfg,
            &[0xA1; 32],
            &[0xB1; 32],
            &[0xC1; 32],
        )
        .unwrap();
        let (sh, s_pending) =
            handshake::server_respond_deterministic(&s_cfg, &ch, &[0xD1; 32], &[0xE1; 32])
                .unwrap();
        let (c_keys, cf) = handshake::client_finish(c_state, &sh).unwrap();
        let s_keys = handshake::server_verify_client_finished(s_pending, &cf).unwrap();

        assert_eq!(c_keys.k_c2s, s_keys.k_c2s);
        assert_eq!(c_keys.k_s2c, s_keys.k_s2c);
        assert_ne!(c_keys.k_c2s, c_keys.k_s2c); // Directional separation blocks reflection

        // Encrypt & decrypt a record using NIBBLX-512 v4.0.1 SIV with derived session keys
        let nonce0 = handshake::SessionKeys::record_nonce(&c_keys.n_c2s, 0);
        let mut payload = *b"Post-Quantum NIBBLX-512 SIV record #0";
        let orig = payload;
        let tag = encrypt_in_place(
            &c_keys.k_c2s,
            &nonce0,
            b"rec-0",
            c_keys.profile,
            &mut payload,
        )
        .unwrap();
        assert_ne!(payload, orig);
        decrypt_in_place(
            &s_keys.k_c2s,
            &nonce0,
            b"rec-0",
            s_keys.profile,
            &mut payload,
            &tag,
        )
        .unwrap();
        assert_eq!(payload, orig);

        // 2. Mode B (256-bit PSK Authenticated, SovereignMax256)
        let psk = [0x77u8; 32];
        let c_psk = handshake::HandshakeConfig::psk_authenticated(Profile::SovereignMax256, psk, true);
        let s_psk = handshake::HandshakeConfig::psk_authenticated(Profile::SovereignMax256, psk, true);
        let (c_st2, ch2) = handshake::client_init_deterministic(
            c_psk,
            &[0xA2; 32],
            &[0xB2; 32],
            &[0xC2; 32],
        )
        .unwrap();
        let (sh2, s_pend2) =
            handshake::server_respond_deterministic(&s_psk, &ch2, &[0xD2; 32], &[0xE2; 32])
                .unwrap();
        let (ck2, cf2) = handshake::client_finish(c_st2, &sh2).unwrap();
        let sk2 = handshake::server_verify_client_finished(s_pend2, &cf2).unwrap();
        assert_eq!(ck2.k_c2s, sk2.k_c2s);

        // 3. STRICT POLICY LOCK: MITM strips FLAG_USE_PSK -> Server MUST reject BEFORE KEM!
        let mut stripped_ch = ch2;
        let stripped_flags = constants::FLAG_REQUIRE_CLIENT_FINISHED; // FLAG_USE_PSK cleared!
        stripped_ch[12..14].copy_from_slice(&stripped_flags.to_le_bytes());
        assert_eq!(
            handshake::server_respond_deterministic(&s_psk, &stripped_ch, &[0xD2; 32], &[0xE2; 32])
                .err(),
            Some(PqError::PolicyViolation)
        );

        // 4. MITM profile downgrade (SovereignMax256 0x0404 -> EnterpriseSiv256 0x0402) MUST fail!
        let mut downgraded_ch = ch2;
        downgraded_ch[10..12]
            .copy_from_slice(&(Profile::EnterpriseSiv256.ver_profile_id() as u16).to_le_bytes());
        assert_eq!(
            handshake::server_respond_deterministic(
                &s_psk,
                &downgraded_ch,
                &[0xD2; 32],
                &[0xE2; 32]
            )
            .err(),
            Some(PqError::PolicyViolation)
        );

        // 5. Wrong PSK -> server_confirm MUST fail AuthenticationFailed on client
        let s_wrong_psk =
            handshake::HandshakeConfig::psk_authenticated(Profile::SovereignMax256, [0x88; 32], true);
        let c_psk3 =
            handshake::HandshakeConfig::psk_authenticated(Profile::SovereignMax256, psk, true);
        let (c_st3, ch3) = handshake::client_init_deterministic(
            c_psk3,
            &[0xA3; 32],
            &[0xB3; 32],
            &[0xC3; 32],
        )
        .unwrap();
        let (sh3, _) =
            handshake::server_respond_deterministic(&s_wrong_psk, &ch3, &[0xD3; 32], &[0xE3; 32])
                .unwrap();
        assert_eq!(
            handshake::client_finish(c_st3, &sh3).err(),
            Some(PqError::AuthenticationFailed)
        );
    }

    #[test]
    fn test_handshake_1rtt_and_record_nonce_counter_ceiling() {
        // 1. Valid 1-RTT completion: server releases SessionKeys via into_keys_1rtt()
        let c_1rtt = handshake::HandshakeConfig::ephemeral(Profile::EnterpriseSiv256, false);
        let s_1rtt = handshake::HandshakeConfig::ephemeral(Profile::EnterpriseSiv256, false);
        let (c_st, ch) = handshake::client_init_deterministic(
            c_1rtt,
            &[0x11; 32],
            &[0x22; 32],
            &[0x33; 32],
        )
        .unwrap();
        let (sh, s_pend) =
            handshake::server_respond_deterministic(&s_1rtt, &ch, &[0x44; 32], &[0x55; 32])
                .unwrap();
        let s_keys = s_pend.into_keys_1rtt().unwrap();
        let (c_keys, _cf) = handshake::client_finish(c_st, &sh).unwrap();
        assert_eq!(c_keys.k_c2s, s_keys.k_c2s);
        assert_eq!(c_keys.k_s2c, s_keys.k_s2c);

        // 2. Policy lock: into_keys_1rtt() MUST reject when 2-RTT (FLAG_REQUIRE_CLIENT_FINISHED) was negotiated
        let c_2rtt = handshake::HandshakeConfig::ephemeral(Profile::EnterpriseSiv256, true);
        let s_2rtt = handshake::HandshakeConfig::ephemeral(Profile::EnterpriseSiv256, true);
        let (_, ch2) = handshake::client_init_deterministic(
            c_2rtt,
            &[0x12; 32],
            &[0x23; 32],
            &[0x34; 32],
        )
        .unwrap();
        let (_, s_pend2) =
            handshake::server_respond_deterministic(&s_2rtt, &ch2, &[0x45; 32], &[0x56; 32])
                .unwrap();
        assert_eq!(s_pend2.into_keys_1rtt().err(), Some(PqError::PolicyViolation));

        // 3. Stateful RecordNonceCounter: monotonic send/recv & strict exhaustion at u64::MAX (zero wrap)
        let mut send_ctr = handshake::RecordNonceCounter::from_seq(c_keys.n_c2s, u64::MAX);
        let (seq_max, n_max) = send_ctr.next_nonce().unwrap();
        assert_eq!(seq_max, u64::MAX);
        assert_eq!(n_max, handshake::SessionKeys::record_nonce(&c_keys.n_c2s, u64::MAX));
        assert_eq!(send_ctr.next_nonce().err(), Some(PqError::RekeyRequired));

        // 4. 2-step RFC 6479 128-bit sliding anti-replay window (peek_nonce + commit_recv_seq)
        let mut recv_ctr = s_keys.c2s_counter();
        // Edge case 1: seq == 0 must succeed on first packet
        let n0 = recv_ctr.peek_nonce(0).unwrap();
        assert_eq!(n0, handshake::SessionKeys::record_nonce(&c_keys.n_c2s, 0));
        recv_ctr.commit_recv_seq(0).unwrap();
        // Replay of seq == 0 rejected
        assert_eq!(recv_ctr.peek_nonce(0).err(), Some(PqError::PolicyViolation));

        // Edge case 2 (DoS regression): attacker sends forged seq = u64::MAX; peek_nonce succeeds
        // without mutating state, AEAD tag fails -> commit_recv_seq is NOT called -> valid seq = 1 still accepted!
        assert!(recv_ctr.peek_nonce(u64::MAX).is_ok());
        assert!(recv_ctr.peek_nonce(1).is_ok());
        recv_ctr.commit_recv_seq(1).unwrap();

        // Edge case 3: out-of-order datagrams within 128-packet window
        recv_ctr.commit_recv_seq(5).unwrap();
        assert!(recv_ctr.peek_nonce(2).is_ok());
        recv_ctr.commit_recv_seq(2).unwrap();
        assert_eq!(recv_ctr.peek_nonce(2).err(), Some(PqError::PolicyViolation)); // duplicate blocked
        assert!(recv_ctr.peek_nonce(3).is_ok());
        recv_ctr.commit_recv_seq(3).unwrap();

        // Edge case 4: large forward jump diff >= 128 resets bitmap without u128 shift overflow
        recv_ctr.commit_recv_seq(200).unwrap();
        assert_eq!(recv_ctr.peek_nonce(72).err(), Some(PqError::PolicyViolation)); // diff = 128 -> outside window
        assert!(recv_ctr.peek_nonce(73).is_ok()); // diff = 127 -> inside window
        recv_ctr.commit_recv_seq(73).unwrap();

        // Edge case 5: authenticated u64::MAX exhausts session and requires rekey
        recv_ctr.commit_recv_seq(u64::MAX).unwrap();
        assert_eq!(recv_ctr.peek_nonce(u64::MAX).err(), Some(PqError::RekeyRequired));
    }

    #[test]
    #[should_panic(expected = "KeccakSponge::absorb called after squeeze")]
    fn test_sha3_absorb_after_squeeze_panics() {
        let mut sp = sha3::Shake256::new();
        sp.absorb(b"a");
        let mut out = [0u8; 32];
        sp.squeeze(&mut out);
        sp.absorb(b"b");
    }
}
