//! Standalone `#[inline(never)]` constant-time audit entry points (`--features audit`).
//!
//! Permutation audit entry points (`nibblx512_audit_scalar_permute_{16,20,32}`,
//! `nibblx512_audit_avx2_permute_{16,20,32}_inreg`, and
//! `nibblx512_audit_neon_permute_{16,20,32}_inreg`) are defined directly inside
//! `src/backend/{scalar,avx2,neon}.rs` using shared `macro_rules!` bodies so every
//! exported permutation audit symbol compiles with zero `call`/`bl` instructions and
//! zero audit drift.

use crate::ct_ops;

/// Standalone `ct_eq_slice` symbol for disassembly audit.
#[no_mangle]
#[inline(never)]
pub extern "C" fn nibblx512_audit_ct_eq_slice(a: &[u8; 32], b: &[u8; 32]) -> bool {
    ct_ops::ct_eq_slice(a, b)
}
