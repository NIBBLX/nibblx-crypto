//! Zero-dependency `#![no_std]` constant-time Keccak-f[1600] (FIPS 202: SHA3-256, SHA3-512,
//! SHAKE128, SHAKE256) for FIPS 203 ML-KEM-1024 interoperability.

use nibblx512::ct_ops;

const RC: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808A,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808B,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008A,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000A,
    0x0000_0000_8000_808B,
    0x8000_0000_0000_008B,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800A,
    0x8000_0000_8000_000A,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

const RHO_OFFSETS: [u32; 24] = [
    1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44,
];

const PI_LANES: [usize; 24] = [
    10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1,
];

/// Constant-time 24-round Keccak-f[1600] permutation (0 secret-dependent branches).
#[inline(never)]
pub fn keccak_f1600(st: &mut [u64; 25]) {
    for &rc in &RC {
        // Theta
        let mut bc = [0u64; 5];
        for i in 0..5 {
            bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
        }
        for i in 0..5 {
            let t = bc[(i + 4) % 5] ^ bc[(i + 1) % 5].rotate_left(1);
            for j in (0..25).step_by(5) {
                st[j + i] ^= t;
            }
        }

        // Rho + Pi
        let mut t = st[1];
        for i in 0..24 {
            let j = PI_LANES[i];
            let tmp = st[j];
            st[j] = t.rotate_left(RHO_OFFSETS[i]);
            t = tmp;
        }

        // Chi
        for j in (0..25).step_by(5) {
            let b0 = st[j];
            let b1 = st[j + 1];
            let b2 = st[j + 2];
            let b3 = st[j + 3];
            let b4 = st[j + 4];
            st[j] = b0 ^ ((!b1) & b2);
            st[j + 1] = b1 ^ ((!b2) & b3);
            st[j + 2] = b2 ^ ((!b3) & b4);
            st[j + 3] = b3 ^ ((!b4) & b0);
            st[j + 4] = b4 ^ ((!b0) & b1);
        }

        // Iota
        st[0] ^= rc;
    }
}

/// Zeroizing incremental Keccak sponge for SHA3-256, SHA3-512, SHAKE128, and SHAKE256.
pub struct KeccakSponge<const RATE: usize, const DS: u8> {
    st: [u64; 25],
    pos: usize,
    squeezed: bool,
}

impl<const RATE: usize, const DS: u8> KeccakSponge<RATE, DS> {
    pub const fn new() -> Self {
        Self {
            st: [0u64; 25],
            pos: 0,
            squeezed: false,
        }
    }

    pub fn absorb(&mut self, mut input: &[u8]) {
        assert!(!self.squeezed, "KeccakSponge::absorb called after squeeze");
        while !input.is_empty() {
            let take = (RATE - self.pos).min(input.len());
            for i in 0..take {
                let idx = self.pos + i;
                self.st[idx >> 3] ^= (input[i] as u64) << ((idx & 7) * 8);
            }
            self.pos += take;
            input = &input[take..];
            if self.pos == RATE {
                keccak_f1600(&mut self.st);
                self.pos = 0;
            }
        }
    }

    pub fn finalize_absorb(&mut self) {
        if !self.squeezed {
            self.st[self.pos >> 3] ^= (DS as u64) << ((self.pos & 7) * 8);
            let last = RATE - 1;
            self.st[last >> 3] ^= 0x80u64 << ((last & 7) * 8);
            keccak_f1600(&mut self.st);
            self.pos = 0;
            self.squeezed = true;
        }
    }

    pub fn squeeze(&mut self, mut out: &mut [u8]) {
        self.finalize_absorb();
        while !out.is_empty() {
            if self.pos == RATE {
                keccak_f1600(&mut self.st);
                self.pos = 0;
            }
            let take = (RATE - self.pos).min(out.len());
            for i in 0..take {
                let idx = self.pos + i;
                out[i] = (self.st[idx >> 3] >> ((idx & 7) * 8)) as u8;
            }
            self.pos += take;
            out = &mut out[take..];
        }
    }
}

impl<const RATE: usize, const DS: u8> Default for KeccakSponge<RATE, DS> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const RATE: usize, const DS: u8> Drop for KeccakSponge<RATE, DS> {
    fn drop(&mut self) {
        ct_ops::secure_zeroize_u64(&mut self.st);
    }
}

/// FIPS 202 SHA3-256 (`rate = 136`, domain suffix `0x06`).
pub fn sha3_256(parts: &[&[u8]]) -> [u8; 32] {
    let mut sp = KeccakSponge::<136, 0x06>::new();
    for p in parts {
        sp.absorb(p);
    }
    let mut out = [0u8; 32];
    sp.squeeze(&mut out);
    out
}

/// FIPS 202 SHA3-512 (`rate = 72`, domain suffix `0x06`).
pub fn sha3_512(parts: &[&[u8]]) -> [u8; 64] {
    let mut sp = KeccakSponge::<72, 0x06>::new();
    for p in parts {
        sp.absorb(p);
    }
    let mut out = [0u8; 64];
    sp.squeeze(&mut out);
    out
}

/// FIPS 202 SHAKE128 XOF (`rate = 168`, domain suffix `0x1F`).
pub type Shake128 = KeccakSponge<168, 0x1F>;

/// FIPS 202 SHAKE256 XOF (`rate = 136`, domain suffix `0x1F`).
pub type Shake256 = KeccakSponge<136, 0x1F>;

/// One-shot SHAKE256 into fixed output buffer.
pub fn shake256_into(parts: &[&[u8]], out: &mut [u8]) {
    let mut sp = Shake256::new();
    for p in parts {
        sp.absorb(p);
    }
    sp.squeeze(out);
}
