//! Exported `#[inline(never)]` audit symbols (`--features audit`) for `llvm-objdump`
//! 0-branch and 0-division verification of `nibblx-pq`.

#![allow(unsafe_code)]

use crate::mlkem1024::{self, CT_LEN, DK_LEN};
use crate::ntt;

#[no_mangle]
#[inline(never)]
pub extern "C" fn nibblx_pq_audit_montgomery_reduce(a: i32) -> i16 {
    ntt::montgomery_reduce(a)
}

#[no_mangle]
#[inline(never)]
pub extern "C" fn nibblx_pq_audit_barrett_reduce(a: i16) -> i16 {
    ntt::barrett_reduce(a)
}

#[no_mangle]
#[inline(never)]
pub extern "C" fn nibblx_pq_audit_compress_11(x: u16) -> u16 {
    ntt::compress_d::<11>(x)
}

#[no_mangle]
#[inline(never)]
pub extern "C" fn nibblx_pq_audit_compress_5(x: u16) -> u16 {
    ntt::compress_d::<5>(x)
}

#[no_mangle]
#[inline(never)]
pub extern "C" fn nibblx_pq_audit_compress_1(x: u16) -> u16 {
    ntt::compress_d::<1>(x)
}

#[no_mangle]
#[inline(never)]
pub extern "C" fn nibblx_pq_audit_ct_select_32(
    select_a: u8,
    a: &[u8; 32],
    b: &[u8; 32],
    out: &mut [u8; 32],
) {
    *out = ntt::ct_select_32(select_a, a, b);
}

#[no_mangle]
#[inline(never)]
pub extern "C" fn nibblx_pq_audit_ntt(p: &mut [i16; 256]) {
    ntt::ntt(p);
}

#[no_mangle]
#[inline(never)]
pub extern "C" fn nibblx_pq_audit_inv_ntt(p: &mut [i16; 256]) {
    ntt::inv_ntt(p);
}

#[no_mangle]
#[inline(never)]
pub extern "C" fn nibblx_pq_audit_decaps(
    dk_bytes: &[u8; DK_LEN],
    ct_bytes: &[u8; CT_LEN],
    ss_out: &mut [u8; 32],
) {
    let dk = mlkem1024::DecapsulationKey::from_bytes_unchecked(*dk_bytes);
    let ss = mlkem1024::decaps(&dk, ct_bytes);
    *ss_out = *ss.as_bytes();
}
