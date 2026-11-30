#!/usr/bin/env bash
set -euo pipefail

echo "============================================================"
echo "  NIBBLX-PQ v0.1.0 (ML-KEM-1024 + mmCipher + NIBBLX-512)"
echo "============================================================"

echo ""
echo "[1/5] Clippy Strict Lint Check (--all-targets --all-features -D warnings) & #![no_std]"
cargo clippy --all-targets --all-features --release -- -D warnings
cargo check --no-default-features --lib

echo ""
echo "[2/5] Exhaustive Compress/Decompress/NTT, FIPS 203 KAT, Batch & Handshake Policy Tests"
cargo test --release --all-features

echo ""
echo "[3/5] Miri Strict-Provenance Undefined Behavior Audit"
if rustup toolchain list | grep -q nightly; then
  MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test --all-features
else
  echo "  [SKIP] nightly toolchain not installed"
fi

echo ""
echo "[4/5] llvm-objdump 0-Branch Leaf & 0-Division Kernel Disassembly Audit"
CARGO_PROFILE_RELEASE_LTO=off cargo build --release --features audit --lib
python3 audit/check_pq_disasm.py x86_64 target/release/libnibblx_pq.rlib
if rustup target list --installed | grep -q aarch64-unknown-linux-gnu; then
  CARGO_PROFILE_RELEASE_LTO=off cargo build --release --features audit --target aarch64-unknown-linux-gnu --lib
  python3 audit/check_pq_disasm.py aarch64 target/aarch64-unknown-linux-gnu/release/libnibblx_pq.rlib
fi

echo ""
echo "[5/5] dudect Constant-Time Timing Audit on ML-KEM-1024.Decaps (< 4.5)"
cargo run --release --example dudect_pq -- 10000

echo ""
echo "============================================================"
echo "  ALL NIBBLX-PQ VERIFICATION GATES PASSED"
echo "============================================================"
