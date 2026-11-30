#!/usr/bin/env python3
"""
Disassembly Constant-Time & Division-Free Audit Gate for `nibblx-pq` (ML-KEM-1024):
  1. Strict 0-branch, 0-call, 0-division on leaf primitives (min >= 4 insns, rejects tail-call stubs):
     montgomery_reduce, barrett_reduce, compress_{11,5,1}, ct_select_32
  2. Strict 0-division on actual full-body inner kernels (min >= 20 insns, no wrapper stubs):
     nibblx_pq::ntt::ntt, nibblx_pq::ntt::inv_ntt,
     nibblx_pq::mlkem1024::decaps, nibblx_pq::sha3::keccak_f1600
  3. Whole-crate 0-division scan across EVERY instruction in `libnibblx_pq.rlib`.
"""

import re
import shutil
import subprocess
import sys

BRANCH_OR_DIV_X86 = re.compile(
    r"^\s*[0-9a-f]+:\s+(?:[0-9a-f]{2}\s+)+\s*(j[a-z]+|call|callq|div|idiv|divq|idivq)\b",
    re.IGNORECASE,
)
DIV_ONLY_X86 = re.compile(
    r"^\s*[0-9a-f]+:\s+(?:[0-9a-f]{2}\s+)+\s*(div|idiv|divq|idivq)\b",
    re.IGNORECASE,
)
BRANCH_OR_DIV_ARM = re.compile(
    r"^\s*[0-9a-f]+:\s+[0-9a-f]{8}\s+(b|b\.[a-z]+|bl|br|blr|cbz|cbnz|tbz|tbnz|udiv|sdiv)\b",
    re.IGNORECASE,
)
DIV_ONLY_ARM = re.compile(
    r"^\s*[0-9a-f]+:\s+[0-9a-f]{8}\s+(udiv|sdiv)\b",
    re.IGNORECASE,
)
INSN_X86 = re.compile(r"^\s*[0-9a-f]+:\s+(?:[0-9a-f]{2}\s+)+\s*\S+")
INSN_ARM = re.compile(r"^\s*[0-9a-f]+:\s+[0-9a-f]{8}\s+\S+")
SYM_HDR = re.compile(r"^[0-9a-f]+\s+<([^>]+)>:")

STRICT_LEAF_SYMS = [
    ("nibblx_pq_audit_montgomery_reduce", 4),
    ("nibblx_pq_audit_barrett_reduce", 4),
    ("nibblx_pq_audit_compress_11", 4),
    ("nibblx_pq_audit_compress_5", 4),
    ("nibblx_pq_audit_compress_1", 4),
    ("nibblx_pq_audit_ct_select_32", 10),
]

INNER_KERNEL_SYMS = [
    ("nibblx_pq::ntt::ntt", 20),
    ("nibblx_pq::ntt::inv_ntt", 20),
    ("nibblx_pq::mlkem1024::decaps", 20),
    ("nibblx_pq::sha3::keccak_f1600", 20),
]


def find_objdump(arch: str):
    for tool in ["llvm-objdump", f"{arch}-linux-gnu-objdump", "objdump"]:
        p = shutil.which(tool)
        if p:
            return p
    sys.exit("ERROR: llvm-objdump / objdump not found.")


def parse_functions(asm: str, insn_re):
    funcs = {}
    cur = None
    for line in asm.splitlines():
        m = SYM_HDR.match(line)
        if m:
            cur = m.group(1)
            funcs.setdefault(cur, [])
            continue
        if cur is not None:
            if not line.strip():
                cur = None
                continue
            if insn_re.match(line):
                funcs[cur].append(line)
    return funcs


def find_symbol_body(funcs, target: str):
    # Match exact symbol name or Rust demangled `target::h<hex>`
    exact_re = re.compile(rf"^{re.escape(target)}(?:::h[0-9a-f]+)?$")
    for name, body in funcs.items():
        if exact_re.match(name):
            return name, body
    return None, []


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("x86_64", "aarch64"):
        sys.exit("Usage: check_pq_disasm.py <x86_64|aarch64> <rlib>")
    arch, binary = sys.argv[1], sys.argv[2]
    tool = find_objdump(arch)
    cmd = [tool, "-d", "-C"]
    if arch == "x86_64":
        cmd += ["--x86-asm-syntax=intel"] if "llvm-objdump" in tool else ["-M", "intel"]
    cmd.append(binary)
    asm = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout

    leaf_re = BRANCH_OR_DIV_X86 if arch == "x86_64" else BRANCH_OR_DIV_ARM
    div_re = DIV_ONLY_X86 if arch == "x86_64" else DIV_ONLY_ARM
    insn_re = INSN_X86 if arch == "x86_64" else INSN_ARM
    funcs = parse_functions(asm, insn_re)
    failed = False

    print(f"=== nibblx-pq Disassembly Audit ({arch}) using {tool} ===")
    for sym, min_insns in STRICT_LEAF_SYMS:
        matched, body = find_symbol_body(funcs, sym)
        if not body:
            print(f"  [FAIL] Leaf symbol not found: {sym}")
            failed = True
            continue
        if len(body) < min_insns:
            print(f"  [FAIL] {matched}: only {len(body)} insns (< {min_insns}; possible tail-call stub)")
            failed = True
            continue
        hits = [ln for ln in body if leaf_re.match(ln)]
        if hits:
            print(f"  [FAIL] {matched}: {len(hits)} branch/call/div instructions found")
            for h in hits[:5]:
                print(f"    {h}")
            failed = True
        else:
            print(f"  [PASS] {matched}: 0 branches, 0 calls, 0 divs ({len(body)} insns)")

    for sym, min_insns in INNER_KERNEL_SYMS:
        matched, body = find_symbol_body(funcs, sym)
        if not body:
            print(f"  [FAIL] Inner kernel symbol not found: {sym}")
            failed = True
            continue
        if len(body) < min_insns:
            print(f"  [FAIL] {matched}: only {len(body)} insns (< {min_insns}; possible stub)")
            failed = True
            continue
        hits = [ln for ln in body if div_re.match(ln)]
        if hits:
            print(f"  [FAIL] {matched}: {len(hits)} hardware division instructions found")
            for h in hits[:5]:
                print(f"    {h}")
            failed = True
        else:
            print(f"  [PASS] {matched}: 0 hardware divisions ({len(body)} insns)")

    # Whole-crate zero-division scan across EVERY function in libnibblx_pq.rlib
    total_insns = 0
    total_funcs = 0
    crate_div_hits = []
    for name, body in funcs.items():
        if not body:
            continue
        total_funcs += 1
        total_insns += len(body)
        for ln in body:
            if div_re.match(ln):
                crate_div_hits.append((name, ln))

    if crate_div_hits:
        print(f"  [FAIL] Whole-crate scan: {len(crate_div_hits)} hardware division(s) found!")
        for name, ln in crate_div_hits[:10]:
            print(f"    [{name}] {ln}")
        failed = True
    else:
        print(
            f"  [PASS] Whole-crate zero-division scan: 0 hardware divisions across "
            f"{total_funcs} functions ({total_insns} insns)"
        )

    if failed:
        sys.exit(1)
    print(f"=== nibblx-pq {arch} DISASSEMBLY AUDIT: PASS ===")


if __name__ == "__main__":
    main()
