//! 1-RTT / 2-RTT Post-Quantum Handshake State Machine (`ClientHello` / `ServerHello` / `ClientFinished`)
//! over ML-KEM-1024 and NIBBLX-512 v4.0.1 $P_{20}$ / $P_{32}$ Sponge Key Schedule.
//!
//! Supports:
//! - Mode A (Ephemeral Only): `FLAG_USE_PSK = 0`, `DOM_PQ_EXTRACT = 0x51`.
//! - Mode B (256-bit PSK Authenticated): `FLAG_USE_PSK = 1`, `DOM_PQ_EXTRACT_PSK = 0x59`.
//! - Strict Policy Lock: when `HandshakeConfig.require_psk == true`, ANY packet with
//!   `(flags & FLAG_USE_PSK) == 0` is rejected BEFORE running ML-KEM or deriving keys.

use nibblx512::backend::scalar;
use nibblx512::constants::{CASE_EMPTY, CASE_FULL, CASE_PARTIAL};
use nibblx512::ct_ops;
use nibblx512::state::MorphicState;
use nibblx512::{Profile, KEY_LEN, NONCE_LEN, RATE_BYTES};

use crate::constants::{
    DOM_PQ_CONFIRM_C, DOM_PQ_CONFIRM_S, DOM_PQ_EXTRACT, DOM_PQ_EXTRACT_PSK, DOM_PQ_KEY_C2S,
    DOM_PQ_KEY_S2C, DOM_PQ_NONCE_C2S, DOM_PQ_NONCE_S2C, DOM_PQ_TRANSCRIPT,
    FLAG_REQUIRE_CLIENT_FINISHED, FLAG_USE_PSK, VER_PQ_KEM,
};
use crate::mlkem1024::{
    self, DecapsulationKey, EncapsulationKey, SharedSecret, CT_LEN, EK_LEN,
};
use crate::PqError;

pub const MAGIC_CLIENT_HELLO: &[u8; 8] = b"NPQ4CH\0\0";
pub const MAGIC_SERVER_HELLO: &[u8; 8] = b"NPQ4SH\0\0";
pub const MAGIC_CLIENT_FINISHED: &[u8; 8] = b"NPQ4CF\0\0";

pub const CLIENT_HELLO_LEN: usize = 1616;
pub const SERVER_HELLO_LEN: usize = 1648;
pub const CLIENT_FINISHED_LEN: usize = 48;

const KNOWN_FLAGS_MASK: u16 = FLAG_REQUIRE_CLIENT_FINISHED | FLAG_USE_PSK;

/// Handshake security policy configuration.
#[derive(Clone)]
pub struct HandshakeConfig {
    pub profile: Profile,
    pub require_client_finished: bool,
    pub psk: Option<[u8; KEY_LEN]>,
    /// Policy lock: if `true`, rejects any peer packet without `FLAG_USE_PSK` BEFORE running KEM.
    pub require_psk: bool,
}

impl HandshakeConfig {
    pub fn ephemeral(profile: Profile, require_client_finished: bool) -> Self {
        Self {
            profile,
            require_client_finished,
            psk: None,
            require_psk: false,
        }
    }

    pub fn psk_authenticated(
        profile: Profile,
        psk: [u8; KEY_LEN],
        require_client_finished: bool,
    ) -> Self {
        Self {
            profile,
            require_client_finished,
            psk: Some(psk),
            require_psk: true,
        }
    }

    fn validate_local(&self) -> Result<u16, PqError> {
        if self.require_psk && self.psk.is_none() {
            return Err(PqError::InvalidParameter);
        }
        let mut flags = 0u16;
        if self.require_client_finished {
            flags |= FLAG_REQUIRE_CLIENT_FINISHED;
        }
        if self.psk.is_some() {
            flags |= FLAG_USE_PSK;
        }
        Ok(flags)
    }
}

impl Drop for HandshakeConfig {
    fn drop(&mut self) {
        if let Some(ref mut p) = self.psk {
            ct_ops::secure_zeroize_bytes(p);
        }
    }
}

/// Directional NIBBLX-512 v4.0.1 AEAD session keys and base nonces with RAII zeroization.
#[derive(PartialEq, Eq)]
pub struct SessionKeys {
    pub profile: Profile,
    pub k_c2s: [u8; KEY_LEN],
    pub n_c2s: [u8; NONCE_LEN],
    pub k_s2c: [u8; KEY_LEN],
    pub n_s2c: [u8; NONCE_LEN],
}

impl SessionKeys {
    /// Computes per-record 192-bit nonce `base_nonce ^ (seq_le64 || 0^16)` for monotonic `seq`.
    #[inline(always)]
    pub fn record_nonce(base_nonce: &[u8; NONCE_LEN], seq: u64) -> [u8; NONCE_LEN] {
        let mut out = *base_nonce;
        let sb = seq.to_le_bytes();
        for i in 0..8 {
            out[i] ^= sb[i];
        }
        out
    }

    /// Creates a stateful non-wrapping client-to-server record nonce counter starting at `seq = 0`.
    pub const fn c2s_counter(&self) -> RecordNonceCounter {
        RecordNonceCounter::new(self.n_c2s)
    }

    /// Creates a stateful non-wrapping server-to-client record nonce counter starting at `seq = 0`.
    pub const fn s2c_counter(&self) -> RecordNonceCounter {
        RecordNonceCounter::new(self.n_s2c)
    }
}

/// Stateful non-wrapping 192-bit record nonce counter with 128-bit RFC 6479 sliding
/// anti-replay window.
///
/// - **Send side (`next_nonce`):** monotonically increments via `checked_add(1)` and returns
///   `Err(PqError::RekeyRequired)` after `u64::MAX` (never wraps to `0`).
/// - **Receive side (2-step):** call non-mutating `peek_nonce(seq)` BEFORE AEAD decryption,
///   and call `commit_recv_seq(seq)` ONLY AFTER AEAD tag verification succeeds. This prevents
///   unauthenticated forged `seq = u64::MAX` DoS attacks and supports out-of-order datagrams
///   within a 128-packet sliding window.
pub struct RecordNonceCounter {
    base_nonce: [u8; NONCE_LEN],
    next_seq: Option<u64>,
    recv_max_seq: Option<u64>,
    recv_window: u128,
    recv_exhausted: bool,
}

impl RecordNonceCounter {
    pub const fn new(base_nonce: [u8; NONCE_LEN]) -> Self {
        Self {
            base_nonce,
            next_seq: Some(0),
            recv_max_seq: None,
            recv_window: 0,
            recv_exhausted: false,
        }
    }

    pub const fn from_seq(base_nonce: [u8; NONCE_LEN], start_seq: u64) -> Self {
        Self {
            base_nonce,
            next_seq: Some(start_seq),
            recv_max_seq: None,
            recv_window: 0,
            recv_exhausted: false,
        }
    }

    /// Issues the next `(seq, nonce)` pair and advances monotonically via `checked_add(1)`.
    /// Returns `Err(PqError::RekeyRequired)` once `u64::MAX` has been consumed.
    pub fn next_nonce(&mut self) -> Result<(u64, [u8; NONCE_LEN]), PqError> {
        let seq = self.next_seq.ok_or(PqError::RekeyRequired)?;
        self.next_seq = seq.checked_add(1);
        Ok((seq, SessionKeys::record_nonce(&self.base_nonce, seq)))
    }

    fn check_recv_window(&self, seq: u64) -> Result<(), PqError> {
        if self.recv_exhausted {
            return Err(PqError::RekeyRequired);
        }
        if let Some(max_seq) = self.recv_max_seq {
            if seq <= max_seq {
                let diff = max_seq - seq;
                if diff >= 128 || (self.recv_window & (1u128 << diff)) != 0 {
                    return Err(PqError::PolicyViolation);
                }
            }
        }
        Ok(())
    }

    /// Non-mutating receive-side nonce lookup (Step 1: call BEFORE AEAD tag verification).
    /// Validates `seq` against the 128-bit RFC 6479 sliding window without mutating state.
    pub fn peek_nonce(&self, seq: u64) -> Result<[u8; NONCE_LEN], PqError> {
        self.check_recv_window(seq)?;
        Ok(SessionKeys::record_nonce(&self.base_nonce, seq))
    }

    /// Commits an authenticated `seq` into the 128-bit RFC 6479 sliding anti-replay window
    /// (Step 2: call ONLY AFTER AEAD decryption and tag verification succeed).
    pub fn commit_recv_seq(&mut self, seq: u64) -> Result<(), PqError> {
        self.check_recv_window(seq)?;
        match self.recv_max_seq {
            None => {
                self.recv_max_seq = Some(seq);
                self.recv_window = 1u128;
            }
            Some(max_seq) if seq > max_seq => {
                let diff = seq - max_seq;
                if diff >= 128 {
                    self.recv_window = 1u128;
                } else {
                    self.recv_window = (self.recv_window << diff) | 1u128;
                }
                self.recv_max_seq = Some(seq);
            }
            Some(max_seq) => {
                let diff = max_seq - seq;
                self.recv_window |= 1u128 << diff;
            }
        }
        if seq == u64::MAX {
            self.recv_exhausted = true;
        }
        Ok(())
    }
}

impl Drop for RecordNonceCounter {
    fn drop(&mut self) {
        ct_ops::secure_zeroize_bytes(&mut self.base_nonce);
    }
}

impl Drop for SessionKeys {
    fn drop(&mut self) {
        ct_ops::secure_zeroize_bytes(&mut self.k_c2s);
        ct_ops::secure_zeroize_bytes(&mut self.n_c2s);
        ct_ops::secure_zeroize_bytes(&mut self.k_s2c);
        ct_ops::secure_zeroize_bytes(&mut self.n_s2c);
    }
}

/// Computes the 256-bit NIBBLX-512 sponge transcript hash $H_{\text{tr}}$ over `parts`.
fn compute_transcript_hash(profile: Profile, parts: &[&[u8]]) -> [u64; 4] {
    let rounds = profile.init_rounds();
    let s0 = (VER_PQ_KEM << 48) | (DOM_PQ_TRANSCRIPT << 40) | profile.ver_profile_id();
    let mut st = MorphicState::new([s0, 0, 0, 0, 0, 0, 0, 0]);
    scalar::permute_rounds(&mut st, rounds);

    let total_len: usize = parts.iter().map(|p| p.len()).sum();
    if total_len == 0 {
        st.lanes[7] ^= CASE_EMPTY;
    } else {
        let mut buf = [0u8; RATE_BYTES];
        let mut filled = 0usize;
        let mut absorbed_bytes = 0usize;

        for part in parts {
            let mut off = 0usize;
            while off < part.len() {
                let take = (RATE_BYTES - filled).min(part.len() - off);
                buf[filled..filled + take].copy_from_slice(&part[off..off + take]);
                filled += take;
                off += take;
                absorbed_bytes += take;

                if filled == RATE_BYTES {
                    for i in 0..4 {
                        st.lanes[i] ^= MorphicState::load_le64(&buf[8 * i..]);
                    }
                    if absorbed_bytes < total_len {
                        scalar::permute_rounds(&mut st, rounds);
                    }
                    filled = 0;
                }
            }
        }

        if filled == 0 {
            st.lanes[6] ^= total_len as u64;
            st.lanes[7] ^= CASE_FULL;
        } else {
            buf[filled] = 0x80;
            buf[filled + 1..RATE_BYTES].fill(0);
            for i in 0..4 {
                st.lanes[i] ^= MorphicState::load_le64(&buf[8 * i..]);
            }
            st.lanes[6] ^= total_len as u64;
            st.lanes[7] ^= CASE_PARTIAL;
        }
        ct_ops::secure_zeroize_bytes(&mut buf);
    }

    scalar::permute_rounds(&mut st, rounds);
    [st.lanes[0], st.lanes[1], st.lanes[2], st.lanes[3]]
}

/// Derives 256-bit PRK via Mode A (`DOM_PQ_EXTRACT = 0x51`) or Mode B (`DOM_PQ_EXTRACT_PSK = 0x59`).
fn derive_prk(
    profile: Profile,
    h_tr: &[u64; 4],
    ss: &SharedSecret,
    psk: Option<&[u8; KEY_LEN]>,
) -> [u64; 4] {
    let rounds = profile.init_rounds();
    let mut ss_w = MorphicState::load_key(ss.as_bytes());
    let prk = match psk {
        None => {
            let s0 = (VER_PQ_KEM << 48) | (DOM_PQ_EXTRACT << 40) | profile.ver_profile_id();
            let mut st = MorphicState::new([
                s0, h_tr[0], h_tr[1], h_tr[2], ss_w[0], ss_w[1], ss_w[2], ss_w[3],
            ]);
            scalar::permute_rounds(&mut st, rounds);
            st.lanes[0] ^= h_tr[3];
            st.xor_capacity_key(&ss_w);
            scalar::permute_rounds(&mut st, rounds);
            [
                st.lanes[0] ^ ss_w[0],
                st.lanes[1] ^ ss_w[1],
                st.lanes[2] ^ ss_w[2],
                st.lanes[3] ^ ss_w[3],
            ]
        }
        Some(psk_bytes) => {
            let mut psk_w = MorphicState::load_key(psk_bytes);
            let s0 = (VER_PQ_KEM << 48) | (DOM_PQ_EXTRACT_PSK << 40) | profile.ver_profile_id();
            let mut st = MorphicState::new([
                s0, h_tr[0], h_tr[1], h_tr[2], ss_w[0], ss_w[1], ss_w[2], ss_w[3],
            ]);
            scalar::permute_rounds(&mut st, rounds);
            st.lanes[0] ^= h_tr[3];
            st.xor_capacity_key(&psk_w);
            scalar::permute_rounds(&mut st, rounds);
            st.xor_capacity_key(&ss_w);
            scalar::permute_rounds(&mut st, rounds);
            let out = [
                st.lanes[0] ^ ss_w[0] ^ psk_w[0],
                st.lanes[1] ^ ss_w[1] ^ psk_w[1],
                st.lanes[2] ^ ss_w[2] ^ psk_w[2],
                st.lanes[3] ^ ss_w[3] ^ psk_w[3],
            ];
            ct_ops::secure_zeroize_u64(&mut psk_w);
            out
        }
    };
    ct_ops::secure_zeroize_u64(&mut ss_w);
    prk
}

fn expand_label(profile: Profile, label: u64, h_tr: &[u64; 4], prk: &[u64; 4]) -> [u8; 32] {
    let rounds = profile.init_rounds();
    let s0 = (VER_PQ_KEM << 48) | (label << 40) | profile.ver_profile_id();
    let mut st = MorphicState::new([
        s0, h_tr[0], h_tr[1], h_tr[2], prk[0], prk[1], prk[2], prk[3],
    ]);
    scalar::permute_rounds(&mut st, rounds);
    st.lanes[0] ^= h_tr[3];
    scalar::permute_rounds(&mut st, rounds);
    let mut out = [0u8; 32];
    for i in 0..4 {
        MorphicState::store_le64(&mut out[8 * i..], st.lanes[i] ^ prk[i]);
    }
    out
}

fn derive_session_and_confirms(
    profile: Profile,
    h_tr: &[u64; 4],
    ss: &SharedSecret,
    psk: Option<&[u8; KEY_LEN]>,
) -> (SessionKeys, [u8; 32], [u8; 32]) {
    let mut prk = derive_prk(profile, h_tr, ss, psk);
    let k_c2s = expand_label(profile, DOM_PQ_KEY_C2S, h_tr, &prk);
    let k_s2c = expand_label(profile, DOM_PQ_KEY_S2C, h_tr, &prk);
    let mut nc_full = expand_label(profile, DOM_PQ_NONCE_C2S, h_tr, &prk);
    let mut ns_full = expand_label(profile, DOM_PQ_NONCE_S2C, h_tr, &prk);
    let confirm_c = expand_label(profile, DOM_PQ_CONFIRM_C, h_tr, &prk);
    let confirm_s = expand_label(profile, DOM_PQ_CONFIRM_S, h_tr, &prk);
    ct_ops::secure_zeroize_u64(&mut prk);

    let mut n_c2s = [0u8; NONCE_LEN];
    let mut n_s2c = [0u8; NONCE_LEN];
    n_c2s.copy_from_slice(&nc_full[..NONCE_LEN]);
    n_s2c.copy_from_slice(&ns_full[..NONCE_LEN]);
    ct_ops::secure_zeroize_bytes(&mut nc_full);
    ct_ops::secure_zeroize_bytes(&mut ns_full);

    (
        SessionKeys {
            profile,
            k_c2s,
            n_c2s,
            k_s2c,
            n_s2c,
        },
        confirm_c,
        confirm_s,
    )
}

/// Client-side ephemeral handshake state waiting for `ServerHello`.
pub struct ClientHandshakeState {
    config: HandshakeConfig,
    flags: u16,
    dk: DecapsulationKey,
    client_hello: [u8; CLIENT_HELLO_LEN],
}

/// Server-side pending handshake state waiting for `ClientFinished` (2-RTT mode).
pub struct ServerPendingState {
    keys: SessionKeys,
    expected_client_confirm: [u8; 32],
    flags: u16,
}

impl ServerPendingState {
    /// Releases `SessionKeys` immediately in 1-RTT mode.
    /// Strictly rejects with `PqError::PolicyViolation` if `FLAG_REQUIRE_CLIENT_FINISHED`
    /// (2-RTT) was negotiated.
    pub fn into_keys_1rtt(self) -> Result<SessionKeys, PqError> {
        if (self.flags & FLAG_REQUIRE_CLIENT_FINISHED) != 0 {
            return Err(PqError::PolicyViolation);
        }
        Ok(SessionKeys {
            profile: self.keys.profile,
            k_c2s: self.keys.k_c2s,
            n_c2s: self.keys.n_c2s,
            k_s2c: self.keys.k_s2c,
            n_s2c: self.keys.n_s2c,
        })
    }
}

impl Drop for ServerPendingState {
    fn drop(&mut self) {
        ct_ops::secure_zeroize_bytes(&mut self.expected_client_confirm);
    }
}

/// Client Step 1: generates ephemeral ML-KEM-1024 keypair and builds `ClientHello` (`1,616 B`).
pub fn client_init_deterministic(
    config: HandshakeConfig,
    client_rand: &[u8; 32],
    kem_d: &[u8; 32],
    kem_z: &[u8; 32],
) -> Result<(ClientHandshakeState, [u8; CLIENT_HELLO_LEN]), PqError> {
    let flags = config.validate_local()?;
    let (ek, dk) = mlkem1024::keygen_deterministic(kem_d, kem_z);

    let mut ch = [0u8; CLIENT_HELLO_LEN];
    ch[0..8].copy_from_slice(MAGIC_CLIENT_HELLO);
    ch[8..10].copy_from_slice(&(VER_PQ_KEM as u16).to_le_bytes());
    ch[10..12].copy_from_slice(&(config.profile.ver_profile_id() as u16).to_le_bytes());
    ch[12..14].copy_from_slice(&flags.to_le_bytes());
    ch[14..16].copy_from_slice(&0u16.to_le_bytes());
    ch[16..48].copy_from_slice(client_rand);
    ch[48..48 + EK_LEN].copy_from_slice(ek.as_bytes());

    Ok((
        ClientHandshakeState {
            config,
            flags,
            dk,
            client_hello: ch,
        },
        ch,
    ))
}

/// Server Step 1: strictly validates `ClientHello` (enforcing `require_psk` policy lock BEFORE
/// running ML-KEM), encapsulates `SS`, derives session keys, and builds `ServerHello` (`1,648 B`).
pub fn server_respond_deterministic(
    config: &HandshakeConfig,
    client_hello: &[u8; CLIENT_HELLO_LEN],
    server_rand: &[u8; 32],
    kem_m: &[u8; 32],
) -> Result<([u8; SERVER_HELLO_LEN], ServerPendingState), PqError> {
    let local_flags = config.validate_local()?;

    if &client_hello[0..8] != MAGIC_CLIENT_HELLO {
        return Err(PqError::InvalidPacket);
    }
    let ver = u16::from_le_bytes([client_hello[8], client_hello[9]]);
    if ver != (VER_PQ_KEM as u16) {
        return Err(PqError::InvalidPacket);
    }
    let prof_id = u16::from_le_bytes([client_hello[10], client_hello[11]]);
    let peer_profile = Profile::from_ver_id(prof_id).ok_or(PqError::InvalidPacket)?;
    if peer_profile != config.profile {
        return Err(PqError::PolicyViolation);
    }
    let peer_flags = u16::from_le_bytes([client_hello[12], client_hello[13]]);
    let reserved = u16::from_le_bytes([client_hello[14], client_hello[15]]);
    if reserved != 0 || (peer_flags & !KNOWN_FLAGS_MASK) != 0 {
        return Err(PqError::InvalidPacket);
    }

    // STRICT POLICY LOCK: Reject missing FLAG_USE_PSK BEFORE running ML-KEM or deriving keys!
    let peer_uses_psk = (peer_flags & FLAG_USE_PSK) != 0;
    if config.require_psk && !peer_uses_psk {
        return Err(PqError::PolicyViolation);
    }
    if !peer_uses_psk && (local_flags & FLAG_USE_PSK) != 0 {
        return Err(PqError::PolicyViolation);
    }
    if peer_uses_psk && config.psk.is_none() {
        return Err(PqError::PolicyViolation);
    }
    if config.require_client_finished && (peer_flags & FLAG_REQUIRE_CLIENT_FINISHED) == 0 {
        return Err(PqError::PolicyViolation);
    }

    let mut ek_raw = [0u8; EK_LEN];
    ek_raw.copy_from_slice(&client_hello[48..48 + EK_LEN]);
    let ek = EncapsulationKey::from_bytes(ek_raw)?;
    let (ss, ct) = mlkem1024::encaps_deterministic(&ek, kem_m)?;

    let mut sh = [0u8; SERVER_HELLO_LEN];
    sh[0..8].copy_from_slice(MAGIC_SERVER_HELLO);
    sh[8..10].copy_from_slice(&(VER_PQ_KEM as u16).to_le_bytes());
    sh[10..12].copy_from_slice(&(peer_profile.ver_profile_id() as u16).to_le_bytes());
    sh[12..14].copy_from_slice(&peer_flags.to_le_bytes());
    sh[14..16].copy_from_slice(&0u16.to_le_bytes());
    sh[16..48].copy_from_slice(server_rand);
    sh[48..48 + CT_LEN].copy_from_slice(&ct);

    let h_tr = compute_transcript_hash(peer_profile, &[client_hello, &sh[..1616]]);
    let psk_opt = if peer_uses_psk {
        config.psk.as_ref()
    } else {
        None
    };
    let (keys, confirm_c, confirm_s) = derive_session_and_confirms(peer_profile, &h_tr, &ss, psk_opt);
    sh[1616..1648].copy_from_slice(&confirm_s);

    Ok((
        sh,
        ServerPendingState {
            keys,
            expected_client_confirm: confirm_c,
            flags: peer_flags,
        },
    ))
}

/// Client Step 2: validates `ServerHello` (enforcing `require_psk` and exact flag/profile echo
/// BEFORE decapsulation), verifies `server_confirm`, derives `SessionKeys`, and builds `ClientFinished`.
pub fn client_finish(
    state: ClientHandshakeState,
    server_hello: &[u8; SERVER_HELLO_LEN],
) -> Result<(SessionKeys, [u8; CLIENT_FINISHED_LEN]), PqError> {
    if &server_hello[0..8] != MAGIC_SERVER_HELLO {
        return Err(PqError::InvalidPacket);
    }
    let ver = u16::from_le_bytes([server_hello[8], server_hello[9]]);
    let prof_id = u16::from_le_bytes([server_hello[10], server_hello[11]]);
    let sh_flags = u16::from_le_bytes([server_hello[12], server_hello[13]]);
    let reserved = u16::from_le_bytes([server_hello[14], server_hello[15]]);
    if ver != (VER_PQ_KEM as u16) || reserved != 0 || (sh_flags & !KNOWN_FLAGS_MASK) != 0 {
        return Err(PqError::InvalidPacket);
    }
    if prof_id != (state.config.profile.ver_profile_id() as u16) || sh_flags != state.flags {
        return Err(PqError::PolicyViolation);
    }
    if state.config.require_psk && (sh_flags & FLAG_USE_PSK) == 0 {
        return Err(PqError::PolicyViolation);
    }

    let mut ct = [0u8; CT_LEN];
    ct.copy_from_slice(&server_hello[48..48 + CT_LEN]);
    let ss = mlkem1024::decaps(&state.dk, &ct);

    let h_tr = compute_transcript_hash(
        state.config.profile,
        &[&state.client_hello, &server_hello[..1616]],
    );
    let psk_opt = if (sh_flags & FLAG_USE_PSK) != 0 {
        state.config.psk.as_ref()
    } else {
        None
    };
    let (keys, confirm_c, confirm_s) =
        derive_session_and_confirms(state.config.profile, &h_tr, &ss, psk_opt);

    if !ct_ops::ct_eq_slice(&confirm_s, &server_hello[1616..1648]) {
        return Err(PqError::AuthenticationFailed);
    }

    let mut cf = [0u8; CLIENT_FINISHED_LEN];
    cf[0..8].copy_from_slice(MAGIC_CLIENT_FINISHED);
    cf[8..10].copy_from_slice(&(VER_PQ_KEM as u16).to_le_bytes());
    cf[10..12].copy_from_slice(&sh_flags.to_le_bytes());
    cf[12..16].copy_from_slice(&0u32.to_le_bytes());
    cf[16..48].copy_from_slice(&confirm_c);

    Ok((keys, cf))
}

/// Server Step 2 (2-RTT): verifies `ClientFinished` in constant time and releases `SessionKeys`.
pub fn server_verify_client_finished(
    pending: ServerPendingState,
    client_finished: &[u8; CLIENT_FINISHED_LEN],
) -> Result<SessionKeys, PqError> {
    if &client_finished[0..8] != MAGIC_CLIENT_FINISHED {
        return Err(PqError::InvalidPacket);
    }
    let ver = u16::from_le_bytes([client_finished[8], client_finished[9]]);
    let cf_flags = u16::from_le_bytes([client_finished[10], client_finished[11]]);
    let reserved = u32::from_le_bytes([
        client_finished[12],
        client_finished[13],
        client_finished[14],
        client_finished[15],
    ]);
    if ver != (VER_PQ_KEM as u16) || cf_flags != pending.flags || reserved != 0 {
        return Err(PqError::InvalidPacket);
    }
    if !ct_ops::ct_eq_slice(&pending.expected_client_confirm, &client_finished[16..48]) {
        return Err(PqError::AuthenticationFailed);
    }
    Ok(SessionKeys {
        profile: pending.keys.profile,
        k_c2s: pending.keys.k_c2s,
        n_c2s: pending.keys.n_c2s,
        k_s2c: pending.keys.k_s2c,
        n_s2c: pending.keys.n_s2c,
    })
}
