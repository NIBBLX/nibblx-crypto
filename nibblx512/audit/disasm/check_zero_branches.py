#!/usr/bin/env python3
"""
Cross-Architecture 0-Branch & 0-Call Constant-Time Disassembly Audit Gate for NIBBLX-512 v4.0.0.
Verifies ALL 6 exported permutation symbols per architecture (Scalar + SIMD for P16, P20, P32):
  - 0 forbidden branch, call, or variable-time division mnemonics
  - >= MIN_INSNS (500) instructions per symbol (anti-wrapper gate)

Usage:
  python3 audit/disasm/check_zero_branches.py x86_64 <path-to-libnibblx512.rlib>
  python3 audit/disasm/check_zero_branches.py aarch64 <path-to-aarch64-libnibblx512.rlib>
"""

import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile

MIN_INSNS = 500

FORBIDDEN_X86_64 = re.compile(
    r"^\s*[0-9a-f]+:\s+(?:[0-9a-f]{2}\s+)+\s*(j[a-z]+|call|callq|div|idiv|divq|idivq)\b",
    re.IGNORECASE,
)
FORBIDDEN_AARCH64 = re.compile(
    r"^\s*[0-9a-f]+:\s+[0-9a-f]{8}\s+(b|b\.[a-z]+|bl|br|blr|cbz|cbnz|tbz|tbnz|udiv|sdiv)\b",
    re.IGNORECASE,
)

SYMBOLS_BY_ARCH = {
    "x86_64": [
        "nibblx512_audit_scalar_permute_16",
        "nibblx512_audit_scalar_permute_20",
        "nibblx512_audit_scalar_permute_32",
        "nibblx512_audit_avx2_permute_16_inreg",
        "nibblx512_audit_avx2_permute_20_inreg",
        "nibblx512_audit_avx2_permute_32_inreg",
    ],
    "aarch64": [
        "nibblx512_audit_scalar_permute_16",
        "nibblx512_audit_scalar_permute_20",
        "nibblx512_audit_scalar_permute_32",
        "nibblx512_audit_neon_permute_16_inreg",
        "nibblx512_audit_neon_permute_20_inreg",
        "nibblx512_audit_neon_permute_32_inreg",
    ],
}


def find_objdump(arch: str):
    for tool in ["llvm-objdump", f"{arch}-linux-gnu-objdump", "objdump"]:
        path = shutil.which(tool)
        if path:
            return path
    sys.exit("ERROR: Neither llvm-objdump nor objdump found in PATH.")


def disassemble(tool: str, arch: str, binary: str) -> str:
    if not os.path.exists(binary):
        sys.exit(f"ERROR: Binary not found: {binary}")
    base_cmd = [tool, "-d"]
    if arch == "x86_64":
        if "llvm-objdump" in tool:
            base_cmd += ["--x86-asm-syntax=intel"]
        else:
            base_cmd += ["-M", "intel"]

    if binary.endswith(".rlib"):
        ar_tool = shutil.which("ar") or shutil.which("llvm-ar")
        if not ar_tool:
            sys.exit("ERROR: Neither ar nor llvm-ar found in PATH to extract .rlib members.")
        abs_binary = os.path.abspath(binary)
        with tempfile.TemporaryDirectory(prefix="nibblx512_disasm_") as tmpdir:
            ar_proc = subprocess.run(
                [ar_tool, "x", abs_binary],
                cwd=tmpdir,
                capture_output=True,
                text=True,
            )
            if ar_proc.returncode != 0:
                sys.stderr.write(ar_proc.stderr)
                sys.exit(f"ERROR: {ar_tool} x failed with exit status {ar_proc.returncode}")
            objs = sorted(glob.glob(os.path.join(tmpdir, "*.o")))
            if not objs:
                sys.exit(f"ERROR: No *.o object files extracted from {binary}")
            proc = subprocess.run(base_cmd + objs, capture_output=True, text=True)
            if proc.returncode != 0:
                sys.stderr.write(proc.stderr)
                sys.exit(f"ERROR: {tool} exited with status {proc.returncode}")
            return proc.stdout

    proc = subprocess.run(base_cmd + [binary], capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        sys.exit(f"ERROR: {tool} exited with status {proc.returncode}")
    return proc.stdout


def extract_function_lines(asm: str, sym: str):
    lines = asm.splitlines()
    collecting = False
    out = []
    hdr_re = re.compile(rf"^[0-9a-f]+\s+<.*{re.escape(sym)}.*>:")
    for line in lines:
        if hdr_re.match(line):
            collecting = True
            out = []
            continue
        if collecting:
            if not line.strip() or re.match(r"^[0-9a-f]+\s+<.*>:", line):
                break
            out.append(line)
    return out


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in SYMBOLS_BY_ARCH:
        sys.exit("Usage: check_zero_branches.py <x86_64|aarch64> <binary-or-rlib>")

    arch, binary = sys.argv[1], sys.argv[2]
    tool = find_objdump(arch)
    print(f"=== Disassembly Audit ({arch}, 6 symbols) using {tool} on {binary} ===")
    asm = disassemble(tool, arch, binary)
    forb_re = FORBIDDEN_X86_64 if arch == "x86_64" else FORBIDDEN_AARCH64

    failed = False
    for sym in SYMBOLS_BY_ARCH[arch]:
        body = extract_function_lines(asm, sym)
        if not body:
            print(f"  [FAIL] Symbol not found: {sym}")
            failed = True
            continue
        if len(body) < MIN_INSNS:
            print(
                f"  [FAIL] {sym}: only {len(body)} instructions (< {MIN_INSNS} minimum; "
                "possible thin wrapper or missing inlining)"
            )
            failed = True
            continue
        hits = [ln for ln in body if forb_re.match(ln)]
        if hits:
            print(f"  [FAIL] {sym}: {len(hits)} forbidden branch/call/div instructions found:")
            for h in hits[:10]:
                print(f"    {h}")
            failed = True
        else:
            print(
                f"  [PASS] {sym}: 0 forbidden branches/calls/divisions ({len(body)} instructions >= {MIN_INSNS})"
            )

    if failed:
        sys.exit(1)
    print(f"=== {arch} ZERO-BRANCH & ZERO-CALL DISASSEMBLY AUDIT (6/6): PASS ===")


if __name__ == "__main__":
    main()
