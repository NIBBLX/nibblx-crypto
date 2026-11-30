//! Reparaz et al. Welch's t-test (`dudect`) constant-time audit for `ML-KEM-1024.Decaps`:
//! Class 0 = valid ciphertext (accepts `K'`) vs. Class 1 = 1-bit tampered ciphertext (implicit rejection `J(z || ct)`).
//!
//! Run:
//!   cargo run --release --example dudect_pq -- 10000

#![allow(clippy::needless_range_loop)]

use std::env;
use std::hint::black_box;
use std::process;

use nibblx_pq::mlkem1024;

const DEFAULT_SAMPLES: usize = 10_000;
const BATCH_SIZE: usize = 500;
const T_THRESHOLD: f64 = 4.5;

#[derive(Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

#[derive(Clone, Copy, Default)]
struct Welford {
    n: u64,
    mean: f64,
    m2: f64,
}

impl Welford {
    fn push(&mut self, x: f64) {
        self.n += 1;
        let d = x - self.mean;
        self.mean += d / (self.n as f64);
        self.m2 += d * (x - self.mean);
    }
    fn variance(&self) -> f64 {
        if self.n < 2 { 0.0 } else { self.m2 / ((self.n - 1) as f64) }
    }
    fn welch_t(&self, other: &Self) -> f64 {
        if self.n < 2 || other.n < 2 {
            return 0.0;
        }
        let den = (self.variance() / (self.n as f64) + other.variance() / (other.n as f64)).sqrt();
        if den == 0.0 { 0.0 } else { (self.mean - other.mean) / den }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn read_ticks() -> u64 {
    unsafe {
        core::arch::x86_64::_mm_lfence();
        let t = core::arch::x86_64::_rdtsc();
        core::arch::x86_64::_mm_lfence();
        t
    }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn read_ticks() -> u64 {
    use std::sync::OnceLock;
    use std::time::Instant;
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    let now = Instant::now();
    let start = *ORIGIN.get_or_init(|| now);
    now.duration_since(start).as_nanos() as u64
}

fn main() {
    let total_samples: usize = env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_SAMPLES);

    let (ek, dk) = mlkem1024::keygen_deterministic(&[0x11; 32], &[0x22; 32]);
    let (_, ct_valid) = mlkem1024::encaps_deterministic(&ek, &[0x33; 32]).unwrap();
    let mut ct_bad = ct_valid;
    ct_bad[777] ^= 0x01;

    let mut rng = SplitMix64(0x5051_D0DE_C700_0450);
    let mut classes = vec![0u8; BATCH_SIZE];
    let mut ticks = vec![0u64; BATCH_SIZE];

    // Calibration batch
    for i in 0..BATCH_SIZE {
        let c = (rng.next_u64() & 1) as u8;
        let ct = if c == 0 { &ct_valid } else { &ct_bad };
        let t0 = read_ticks();
        let ss = mlkem1024::decaps(black_box(&dk), black_box(ct));
        let t1 = read_ticks();
        black_box(ss.as_bytes());
        ticks[i] = t1.wrapping_sub(t0);
    }
    let mut sorted = ticks.clone();
    sorted.sort_unstable();
    let percentiles = [1.00, 0.99, 0.98, 0.95, 0.90, 0.80];
    let mut cutoffs = [u64::MAX; 6];
    for (idx, &p) in percentiles.iter().enumerate() {
        if p < 1.0 {
            let pos = ((BATCH_SIZE as f64) * p) as usize;
            cutoffs[idx] = sorted[pos.min(BATCH_SIZE - 1)];
        }
    }

    let mut stats0 = [Welford::default(); 6];
    let mut stats1 = [Welford::default(); 6];
    let mut done = 0usize;
    while done < total_samples {
        let n = (total_samples - done).min(BATCH_SIZE);
        for i in 0..n {
            classes[i] = (rng.next_u64() & 1) as u8;
        }
        for i in 0..n {
            let ct = if classes[i] == 0 { &ct_valid } else { &ct_bad };
            let t0 = read_ticks();
            let ss = mlkem1024::decaps(black_box(&dk), black_box(ct));
            let t1 = read_ticks();
            black_box(ss.as_bytes());
            ticks[i] = t1.wrapping_sub(t0);
        }
        for i in 0..n {
            let tk = ticks[i];
            let x = tk as f64;
            for k in 0..6 {
                if tk <= cutoffs[k] {
                    if classes[i] == 0 {
                        stats0[k].push(x);
                    } else {
                        stats1[k].push(x);
                    }
                }
            }
        }
        done += n;
    }

    println!("=== ML-KEM-1024 Decaps dudect (valid vs. tampered implicit rejection, {} samples) ===", total_samples);
    let mut max_abs_t = 0.0f64;
    for i in 0..6 {
        let t = stats0[i].welch_t(&stats1[i]);
        if t.abs() > max_abs_t {
            max_abs_t = t.abs();
        }
        println!(
            "  Crop p={:4.2} | n0={:6}, n1={:6} | mean0={:10.1}, mean1={:10.1} | t = {:+6.3}",
            percentiles[i], stats0[i].n, stats1[i].n, stats0[i].mean, stats1[i].mean, t
        );
    }
    println!("  Max |t| = {:.4} (threshold < {:.1}) -> {}", max_abs_t, T_THRESHOLD, if max_abs_t < T_THRESHOLD { "PASS" } else { "FAIL" });
    if max_abs_t >= T_THRESHOLD {
        process::exit(1);
    }
}
