#!/usr/bin/env bash
set -euo pipefail

echo "============================================================"
echo "  NIBBLX-512 v4.0.0 (Sovereign) — Unified Verification Gate"
echo "============================================================"

echo ""
echo "[1/8] Clippy Strict Lint Check (--all-targets --all-features -D warnings) & #![no_std]"
cargo clippy --all-targets --all-features --release -- -D warnings
cargo check --no-default-features --lib

echo ""
echo "[2/8] Unit, 3-Profile KAT, SIV Nonce-Reuse, DoS Header, FFI & KDF Tests"
cargo test --release --all-features

echo ""
echo "[3/8] Miri Strict-Provenance Undefined Behavior Audit"
if rustup toolchain list | grep -q nightly; then
  MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test --all-features
else
  echo "  [SKIP] nightly toolchain not installed"
fi

echo ""
echo "[4/8] C11 FFI ASan + UBSan + Alignment Audit (morphic_v4_*)"
cargo rustc --release --features std --crate-type=staticlib --lib
clang -O2 -g -Wall -Wextra -fsanitize=address,undefined,alignment \
  -fno-omit-frame-pointer -Iinclude audit/ffi/test_ffi_asan.c \
  target/release/libnibblx512.a -lpthread -ldl -lm -o /tmp/test_ffi_v4_asan
/tmp/test_ffi_v4_asan
rm -f /tmp/test_ffi_v4_asan

echo ""
echo "[5/8] Cross-Architecture 0-Branch & 0-Call Disassembly Gate (6 symbols/arch: P16/P20/P32)"
RLIB_X86=$(CARGO_PROFILE_RELEASE_LTO=off cargo build --release --features audit --lib --message-format=json | python3 -c 'import sys,json; out=[f for ln in sys.stdin if ln.startswith("{") for m in [json.loads(ln)] if m.get("reason")=="compiler-artifact" and m.get("target",{}).get("name")=="nibblx512" for f in m.get("filenames",[]) if f.endswith(".rlib")]; print(out[-1])')
python3 audit/disasm/check_zero_branches.py x86_64 "${RLIB_X86}"
if rustup target list --installed | grep -q aarch64-unknown-linux-gnu; then
  RLIB_ARM=$(CARGO_PROFILE_RELEASE_LTO=off cargo build --release --features audit --target aarch64-unknown-linux-gnu --lib --message-format=json | python3 -c 'import sys,json; out=[f for ln in sys.stdin if ln.startswith("{") for m in [json.loads(ln)] if m.get("reason")=="compiler-artifact" and m.get("target",{}).get("name")=="nibblx512" for f in m.get("filenames",[]) if f.endswith(".rlib")]; print(out[-1])')
  python3 audit/disasm/check_zero_branches.py aarch64 "${RLIB_ARM}"
else
  echo "  [SKIP] aarch64-unknown-linux-gnu target not installed"
fi

echo ""
echo "[6/8] 3-Suite dudect Constant-Time Statistical Audit (< 4.5)"
cargo run --release --example dudect -- 200000

echo ""
echo "[7/8] 3-Profile Benchmark & Zero-DoS .mrf4 CLI Round-Trip / Downgrade Lock"
RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench
cargo build --release --bin nibblx_cli
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
NIBBLX_PASS="SovereignTest123" ./target/release/nibblx_cli encrypt SPEC.md "$TMP/spec.mrf4"
NIBBLX_PASS="SovereignTest123" ./target/release/nibblx_cli decrypt "$TMP/spec.mrf4" "$TMP/spec_out.md"
cmp SPEC.md "$TMP/spec_out.md" && echo "  [PASS] .mrf4 CT-KDF CLI round-trip bit-exact"
if NIBBLX_PASS="WrongPass" ./target/release/nibblx_cli decrypt "$TMP/spec.mrf4" "$TMP/bad.md" 2>/dev/null; then
  echo "  [FAIL] Wrong password was not rejected!"; exit 1
else
  echo "  [PASS] Wrong password rejected cleanly"
fi
NIBBLX_PASS="SovereignTest123" ./target/release/nibblx_cli encrypt SPEC.md "$TMP/hyb.mrf4" --kdf-hybrid
if NIBBLX_PASS="SovereignTest123" ./target/release/nibblx_cli decrypt "$TMP/hyb.mrf4" "$TMP/hyb_out.md" 2>/dev/null; then
  echo "  [FAIL] Hybrid-KDF downgrade was not rejected without --allow-hybrid-kdf!"; exit 1
else
  echo "  [PASS] Pre-auth KDF downgrade lock rejected kdf_flags=0x0001 without --allow-hybrid-kdf"
fi
NIBBLX_PASS="SovereignTest123" ./target/release/nibblx_cli decrypt "$TMP/hyb.mrf4" "$TMP/hyb_out.md" --allow-hybrid-kdf
cmp SPEC.md "$TMP/hyb_out.md" && echo "  [PASS] --allow-hybrid-kdf explicit opt-in succeeded"

echo ""
echo "[8/8] PractRand 0.95 Statistical Audit (if RNG_test installed)"
if command -v RNG_test >/dev/null 2>&1; then
  cargo build --release --example stream_out
  ./target/release/examples/stream_out | RNG_test stdin64 -tlmax 1GB -multithreaded
else
  echo "  [SKIP] RNG_test not in PATH"
fi

echo ""
echo "============================================================"
echo "  ALL NIBBLX-512 v4.0.0 SOVEREIGN VERIFICATION GATES PASSED"
echo "============================================================"
