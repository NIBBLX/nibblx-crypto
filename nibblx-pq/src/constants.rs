//! Normative protocol version, flag, and domain separation constants for `nibblx-pq`.
//!
//! Strictly disjoint from `nibblx512 v4.0.1-r3` (`VER_* in {0x0402,0x0403,0x0404,0x040F}`,
//! `DOM_* in {0x01,0x10,0x20,0x21,0x22,0x30,0x40}`).

/// 16-bit Protocol Version ID for ML-KEM-1024 + NIBBLX-512 v4.0.1 handshake.
pub const VER_PQ_KEM: u64 = 0x0450;

/// 8-bit Domain Separation Tags (`0x50..0x59`, strictly disjoint from `.mrf4`).
pub const DOM_PQ_TRANSCRIPT: u64 = 0x50;
pub const DOM_PQ_EXTRACT: u64 = 0x51;
pub const DOM_PQ_KEY_C2S: u64 = 0x52;
pub const DOM_PQ_KEY_S2C: u64 = 0x53;
pub const DOM_PQ_NONCE_C2S: u64 = 0x54;
pub const DOM_PQ_NONCE_S2C: u64 = 0x55;
pub const DOM_PQ_CONFIRM_C: u64 = 0x56;
pub const DOM_PQ_CONFIRM_S: u64 = 0x57;
pub const DOM_PQ_BATCH_GRP: u64 = 0x58;
pub const DOM_PQ_EXTRACT_PSK: u64 = 0x59;

/// Handshake flags (`u16` LE in `ClientHello` / `ServerHello` / `ClientFinished`).
pub const FLAG_REQUIRE_CLIENT_FINISHED: u16 = 0x0001;
pub const FLAG_USE_PSK: u16 = 0x0002;
