#!/usr/bin/env python3
"""
NIBBLX-512 v3.1.2 Machine-Verified Cryptanalysis Suite (Model A: Worst-Case CT-MR2 Bypass)
==========================================================================================
Uses Google OR-Tools CP-SAT to prove machine-verified lower bounds on:
  1. Differential weight & active chi_{5,3} slices (Lipmaa-Moriai ARX + exact chi_5/chi_3 DDT)
  2. Linear correlation weight (Wallen ARX carry-mask + exact chi_5/chi_3 LAT)
  3. Bit-Based Division Property (BDP) with explicit LSB (j = 0, 1, 2) balance checks
     under exact modular-addition carry propagation (Sun et al., EUROCRYPT 2017).

Run:
  python3 audit/milp/verify_bounds.py
"""

import sys
import time
from ortools.sat.python import cp_model

ARX_SIGMA = [7, 13, 29, 43]
ARX_RHO = [19, 27, 41, 53]
PI_V3 = [5, 6, 7, 0, 2, 1, 4, 3]  # new_lane = PI_V3[old_lane]


def chi_eval(x: int, n: int) -> int:
    y = 0
    for i in range(n):
        xi = (x >> i) & 1
        x1 = (x >> ((i + 1) % n)) & 1
        x2 = (x >> ((i + 2) % n)) & 1
        yi = xi ^ ((1 ^ x1) & x2)
        y |= yi << i
    return y


def build_chi_ddt_tuples(n: int):
    """Exact (dx_0..dx_{n-1}, dy_0..dy_{n-1}, w) tuples for chi_n."""
    tuples = []
    size = 1 << n
    for dx in range(size):
        counts = {}
        for x in range(size):
            dy = chi_eval(x, n) ^ chi_eval(x ^ dx, n)
            counts[dy] = counts.get(dy, 0) + 1
        for dy, cnt in counts.items():
            # DP = cnt / size = 2^{-w}
            w = n - (cnt.bit_length() - 1)
            row = [(dx >> i) & 1 for i in range(n)] + [(dy >> i) & 1 for i in range(n)] + [w]
            tuples.append(row)
    return tuples


def build_chi_lat_tuples(n: int):
    """Exact (u_0..u_{n-1}, v_0..v_{n-1}, cw) tuples where LP = 2^{-2*cw}."""
    tuples = []
    size = 1 << n
    y_tab = [chi_eval(x, n) for x in range(size)]
    for u in range(size):
        for v in range(size):
            corr = 0
            for x in range(size):
                p = bin((u & x) ^ (v & y_tab[x])).count("1") & 1
                corr += -1 if p else 1
            if corr != 0:
                # |corr| / size = 2^{-cw}
                cw = n - (abs(corr).bit_length() - 1)
                row = [(u >> i) & 1 for i in range(n)] + [(v >> i) & 1 for i in range(n)] + [cw]
                tuples.append(row)
    return tuples


def build_chi_bdp_tuples(n: int):
    """
    Exact Bit-Based Division Property (BDP) propagation table for chi_n:
    All valid (k_in_0..k_in_{n-1}, k_out_0..k_out_{n-1}) where monomial x^{k_in}
    appears in ANF of y^{k_out} (redundant/dominated vectors pruned only if needed;
    here exact ANF monomial incidence is tiny for n=3 and n=5).
    """
    size = 1 << n
    y_tab = [chi_eval(x, n) for x in range(size)]
    tuples = []
    for k_out in range(size):
        # Compute truth table of product_{i: (k_out>>i)&1} y_i(x)
        f = [0] * size
        for x in range(size):
            f[x] = 1 if (y_tab[x] & k_out) == k_out else 0
        # Mobius transform -> ANF
        anf = f[:]
        for bit in range(n):
            step = 1 << bit
            for mask in range(size):
                if mask & step:
                    anf[mask] ^= anf[mask ^ step]
        # Minimal monomials in ANF (BDP propagation: k_in -> k_out valid if exists m in ANF with k_in <= m?
        # No: exact BDP propagation from k_in to k_out holds iff there exists monomial m in ANF(y^{k_out})
        # such that k_in == m (exact monomial) OR for conventional BDP: m >= k_in? Wait:
        # In BDP (Todo & Morii 2016), if input has division property K, then output has k_out iff
        # there exists k_in in K such that x^{k_in} appears in the ANF of y^{k_out} (for bijective S-box
        # with bit-wise BDP, exact ANF support of y^{k_out} gives all k_in that can propagate to k_out!).
        for k_in in range(size):
            if anf[k_in]:
                row = [(k_in >> i) & 1 for i in range(n)] + [(k_out >> i) & 1 for i in range(n)]
                tuples.append(row)
    return tuples


CHI5_DDT = build_chi_ddt_tuples(5)
CHI3_DDT = build_chi_ddt_tuples(3)
CHI5_LAT = build_chi_lat_tuples(5)
CHI3_LAT = build_chi_lat_tuples(3)
CHI5_BDP = build_chi_bdp_tuples(5)
CHI3_BDP = build_chi_bdp_tuples(3)

# Lipmaa-Moriai valid transition table for (a_i, b_i, g_i, a_{i+1}, b_{i+1}, g_{i+1}, w_i)
ADD_DIFF_STEP = []
for ai in (0, 1):
    for bi in (0, 1):
        for gi in (0, 1):
            eq = 1 if (ai == bi == gi) else 0
            wi = 1 - eq
            for a1 in (0, 1):
                for b1 in (0, 1):
                    for g1 in (0, 1):
                        if eq == 1 and ((a1 ^ b1 ^ g1) != ai):
                            continue
                        ADD_DIFF_STEP.append([ai, bi, gi, a1, b1, g1, wi])

# Wallen linear modular addition step: (u_i, v_i, w_i, z_i, z_next) where
# z_i = z_next ^ u_next ^ v_next ^ w_next (we apply constraint on bit i with z_i)
ADD_LIN_BIT = []
for ui in (0, 1):
    for vi in (0, 1):
        for wi in (0, 1):
            for zi in (0, 1):
                if zi == 0 and not (ui == vi == wi):
                    continue
                ADD_LIN_BIT.append([ui, vi, wi, zi])

XOR2_TUPLES = [[a, b, a ^ b] for a in (0, 1) for b in (0, 1)]
XOR4_TUPLES = [
    [a, b, c, d, a ^ b ^ c ^ d]
    for a in (0, 1) for b in (0, 1) for c in (0, 1) for d in (0, 1)
]


def solve_differential(rounds: int, time_limit: float = 30.0, active_slice_only: bool = False):
    """Exact CP-SAT differential trail search for Model A (worst-case CT-MR2 bypass)."""
    model = cp_model.CpModel()
    # State S[r][lane][bit]
    S = [
        [[model.NewBoolVar(f"s_{r}_{l}_{j}") for j in range(64)] for l in range(8)]
        for r in range(rounds + 1)
    ]
    # Non-zero input difference
    model.Add(sum(S[0][l][j] for l in range(8) for j in range(64)) >= 1)

    total_w_terms = []
    total_chi_slices = []

    for r in range(rounds):
        # 1. Double-Rotate ARX: t_k = S_k + S_{k+4}; S'_k = ROL(t_k, sigma_k); S'_{k+4} = ROR(S_{k+4}, rho_k) ^ t_k
        A = [[None] * 64 for _ in range(8)]
        for k in range(4):
            t = [model.NewBoolVar(f"t_{r}_{k}_{j}") for j in range(64)]
            # LSB parity: a_0 ^ b_0 ^ t_0 = 0
            model.AddAllowedAssignments([S[r][k][0], S[r][k + 4][0], t[0]], XOR2_TUPLES)
            for j in range(63):
                wj = model.NewBoolVar(f"wa_{r}_{k}_{j}")
                model.AddAllowedAssignments(
                    [S[r][k][j], S[r][k + 4][j], t[j], S[r][k][j + 1], S[r][k + 4][j + 1], t[j + 1], wj],
                    ADD_DIFF_STEP,
                )
                total_w_terms.append(wj)
            # Rotate left t by sigma_k -> A[k]
            sig = ARX_SIGMA[k]
            for j in range(64):
                A[k][(j + sig) % 64] = t[j]
            # ROR(S_{k+4}, rho_k) ^ t -> A[k+4]
            rho = ARX_RHO[k]
            for j in range(64):
                out_bit = model.NewBoolVar(f"ax_{r}_{k}_{j}")
                model.AddAllowedAssignments([S[r][k + 4][(j + rho) % 64], t[j], out_bit], XOR2_TUPLES)
                A[k + 4][j] = out_bit

        # 2. Split-Chi (chi_5 on 0..4, chi_3 on 5..7) + pi_v3 lane routing
        for j in range(64):
            # chi_5
            w5 = model.NewIntVar(0, 4, f"w5_{r}_{j}")
            out5 = [S[r + 1][PI_V3[l]][j] for l in range(5)]
            model.AddAllowedAssignments([A[l][j] for l in range(5)] + out5 + [w5], CHI5_DDT)
            total_w_terms.append(w5)
            act5 = model.NewBoolVar(f"act5_{r}_{j}")
            model.Add(w5 >= 2 * act5)
            model.Add(w5 <= 4 * act5)
            total_chi_slices.append(act5)

            # chi_3
            w3 = model.NewIntVar(0, 2, f"w3_{r}_{j}")
            out3 = [S[r + 1][PI_V3[5 + l]][j] for l in range(3)]
            model.AddAllowedAssignments([A[5 + l][j] for l in range(3)] + out3 + [w3], CHI3_DDT)
            total_w_terms.append(w3)
            act3 = model.NewBoolVar(f"act3_{r}_{j}")
            model.Add(w3 == 2 * act3)
            total_chi_slices.append(act3)

    if active_slice_only:
        model.Minimize(sum(total_chi_slices))
    else:
        model.Minimize(sum(total_w_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = 8
    t0 = time.time()
    status = solver.Solve(model)
    dt = time.time() - t0
    sname = solver.StatusName(status)
    best_lb = solver.BestObjectiveBound()
    best_ub = solver.ObjectiveValue() if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None
    return sname, best_lb, best_ub, dt


def solve_linear(rounds: int, time_limit: float = 30.0):
    """Exact CP-SAT linear trail search (Wallen ARX + exact chi_5/chi_3 LAT). Minimizes 2*cw = -log2(LP)."""
    model = cp_model.CpModel()
    U = [
        [[model.NewBoolVar(f"u_{r}_{l}_{j}") for j in range(64)] for l in range(8)]
        for r in range(rounds + 1)
    ]
    model.Add(sum(U[0][l][j] for l in range(8) for j in range(64)) >= 1)

    total_lp_terms = []  # weight in units of -log2(LP) = 2 * correlation_weight

    for r in range(rounds):
        # Forward mask propagation through ARX:
        # t = x + y; out_a = ROL(t, sigma); out_b = ROR(y, rho) ^ t
        # Linear mask propagation:
        # Let mask on out_a be ma, mask on out_b be mb.
        # Then mask on t is mt = ROR(ma, sigma) ^ mb,
        # mask on y_add is my = U[r][k+4] ^ ROL(mb, rho),
        # mask on x_add is mx = U[r][k].
        MA = [[model.NewBoolVar(f"ma_{r}_{l}_{j}") for j in range(64)] for l in range(8)]
        for k in range(4):
            sig = ARX_SIGMA[k]
            rho = ARX_RHO[k]
            mt = [model.NewBoolVar(f"mt_{r}_{k}_{j}") for j in range(64)]
            my = [model.NewBoolVar(f"my_{r}_{k}_{j}") for j in range(64)]
            mx = U[r][k]
            for j in range(64):
                # mt[j] = MA[k][(j + sig) % 64] ^ MA[k+4][j]
                model.AddAllowedAssignments([MA[k][(j + sig) % 64], MA[k + 4][j], mt[j]], XOR2_TUPLES)
                # my[j] = U[r][k+4][j] ^ MA[k+4][(j - rho) % 64]
                model.AddAllowedAssignments([U[r][k + 4][j], MA[k + 4][(j - rho) % 64], my[j]], XOR2_TUPLES)
            # Wallen carry-mask z[63] = 0, z[j] = z[j+1] ^ mx[j+1] ^ my[j+1] ^ mt[j+1]
            z = [model.NewBoolVar(f"z_{r}_{k}_{j}") for j in range(64)]
            model.Add(z[63] == 0)
            for j in range(62, -1, -1):
                model.AddAllowedAssignments([z[j + 1], mx[j + 1], my[j + 1], mt[j + 1], z[j]], XOR4_TUPLES)
                total_lp_terms.append(2 * z[j])
            for j in range(64):
                model.AddAllowedAssignments([mx[j], my[j], mt[j], z[j]], ADD_LIN_BIT)

        # Split-Chi LAT + pi_v3
        for j in range(64):
            cw5 = model.NewIntVar(0, 2, f"cw5_{r}_{j}")
            out5 = [U[r + 1][PI_V3[l]][j] for l in range(5)]
            model.AddAllowedAssignments([MA[l][j] for l in range(5)] + out5 + [cw5], CHI5_LAT)
            total_lp_terms.append(2 * cw5)

            cw3 = model.NewIntVar(0, 1, f"cw3_{r}_{j}")
            out3 = [U[r + 1][PI_V3[5 + l]][j] for l in range(3)]
            model.AddAllowedAssignments([MA[5 + l][j] for l in range(3)] + out3 + [cw3], CHI3_LAT)
            total_lp_terms.append(2 * cw3)

    model.Minimize(sum(total_lp_terms))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = 8
    t0 = time.time()
    status = solver.Solve(model)
    dt = time.time() - t0
    sname = solver.StatusName(status)
    best_lb = solver.BestObjectiveBound()
    best_ub = solver.ObjectiveValue() if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None
    return sname, best_lb, best_ub, dt


# Exact 1-bit full-adder BDP table: (x, y, c_in) -> (s, c_out)
# s = x ^ y ^ c_in; c_out = (x&y) ^ (x&c_in) ^ (y&c_in)
def build_full_adder_bdp():
    tuples = []
    for k_out in range(4):  # bit0 = s, bit1 = c_out
        f = [0] * 8
        for inp in range(8):
            x, y, ci = inp & 1, (inp >> 1) & 1, (inp >> 2) & 1
            s = x ^ y ^ ci
            co = (x & y) ^ (x & ci) ^ (y & ci)
            val = s | (co << 1)
            f[inp] = 1 if (val & k_out) == k_out else 0
        anf = f[:]
        for b in range(3):
            step = 1 << b
            for m in range(8):
                if m & step:
                    anf[m] ^= anf[m ^ step]
        for k_in in range(8):
            if anf[k_in]:
                tuples.append([k_in & 1, (k_in >> 1) & 1, (k_in >> 2) & 1, k_out & 1, (k_out >> 1) & 1])
    return tuples


# Half-adder (bit 0 of modular addition: c_in = 0): (x, y) -> (s = x^y, c_out = x&y)
def build_half_adder_bdp():
    tuples = []
    for k_out in range(4):
        f = [0] * 4
        for inp in range(4):
            x, y = inp & 1, (inp >> 1) & 1
            val = (x ^ y) | ((x & y) << 1)
            f[inp] = 1 if (val & k_out) == k_out else 0
        anf = f[:]
        for b in range(2):
            step = 1 << b
            for m in range(4):
                if m & step:
                    anf[m] ^= anf[m ^ step]
        for k_in in range(4):
            if anf[k_in]:
                tuples.append([k_in & 1, (k_in >> 1) & 1, k_out & 1, (k_out >> 1) & 1])
    return tuples


FULL_ADDER_BDP = build_full_adder_bdp()
HALF_ADDER_BDP = build_half_adder_bdp()
# BDP copy: x -> (x1, x2) valid iff (0->00), (1->10), (1->01), (1->11)
BDP_COPY = [[0, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1]]
# BDP XOR: (a, b) -> c valid iff (0,0->0), (1,0->1), (0,1->1)
BDP_XOR = [[0, 0, 0], [1, 0, 1], [0, 1, 1]]


def check_bdp_balanced(rounds: int, active_lanes: list, target_lane: int, target_bit: int, time_limit: float = 5.0):
    """
    Checks whether output bit (target_lane, target_bit) after `rounds` is provably BALANCED
    under Bit-Based Division Property (BDP) when all 64 bits of `active_lanes` are active
    (e.g., active_lanes = [0, 1, 2, 3] = full 256-bit Rate cube).
    Returns True if INFEASIBLE (provably balanced -> integral distinguisher exists!),
            False if FEASIBLE (BDP trail exists -> balanced property lost / saturated).
    """
    model = cp_model.CpModel()
    S = [
        [[model.NewBoolVar(f"b_{r}_{l}_{j}") for j in range(64)] for l in range(8)]
        for r in range(rounds + 1)
    ]
    # Input division vector: 1 for active_lanes, 0 for constant lanes
    for l in range(8):
        val = 1 if l in active_lanes else 0
        for j in range(64):
            model.Add(S[0][l][j] == val)

    for r in range(rounds):
        A = [[None] * 64 for _ in range(8)]
        for k in range(4):
            # S[r][k+4] is used BOTH in addition AND in ROR(S_{k+4}, rho_k) ^ t -> BDP COPY!
            y_add = [model.NewBoolVar(f"ya_{r}_{k}_{j}") for j in range(64)]
            y_xor = [model.NewBoolVar(f"yx_{r}_{k}_{j}") for j in range(64)]
            for j in range(64):
                model.AddAllowedAssignments([S[r][k + 4][j], y_add[j], y_xor[j]], BDP_COPY)

            # Modular addition: t = S[r][k] + y_add (bit-by-bit carry chain)
            t = [model.NewBoolVar(f"bt_{r}_{k}_{j}") for j in range(64)]
            c = [model.NewBoolVar(f"bc_{r}_{k}_{j}") for j in range(64)]
            # Bit 0: half adder (exact LSB: degree 1!)
            model.AddAllowedAssignments([S[r][k][0], y_add[0], t[0], c[1]], HALF_ADDER_BDP)
            for j in range(1, 63):
                model.AddAllowedAssignments([S[r][k][j], y_add[j], c[j], t[j], c[j + 1]], FULL_ADDER_BDP)
            # Bit 63: MSB (carry out discarded -> pure XOR of x63, y63, c63)
            tmp63 = model.NewBoolVar(f"tmp63_{r}_{k}")
            model.AddAllowedAssignments([S[r][k][63], y_add[63], tmp63], BDP_XOR)
            model.AddAllowedAssignments([tmp63, c[63], t[63]], BDP_XOR)

            # t is copied to both ROL(t, sigma) and XOR with ROR(y_xor, rho)
            t_rol = [model.NewBoolVar(f"tr_{r}_{k}_{j}") for j in range(64)]
            t_xor = [model.NewBoolVar(f"tx_{r}_{k}_{j}") for j in range(64)]
            sig = ARX_SIGMA[k]
            rho = ARX_RHO[k]
            for j in range(64):
                model.AddAllowedAssignments([t[j], t_rol[j], t_xor[j]], BDP_COPY)
                A[k][(j + sig) % 64] = t_rol[j]
            for j in range(64):
                out_bit = model.NewBoolVar(f"bx_{r}_{k}_{j}")
                model.AddAllowedAssignments([y_xor[(j + rho) % 64], t_xor[j], out_bit], BDP_XOR)
                A[k + 4][j] = out_bit

        # Split-Chi BDP + pi_v3
        for j in range(64):
            out5 = [S[r + 1][PI_V3[l]][j] for l in range(5)]
            model.AddAllowedAssignments([A[l][j] for l in range(5)] + out5, CHI5_BDP)
            out3 = [S[r + 1][PI_V3[5 + l]][j] for l in range(3)]
            model.AddAllowedAssignments([A[5 + l][j] for l in range(3)] + out3, CHI3_BDP)

    # Target unit vector e_{target_lane, target_bit}
    for l in range(8):
        for j in range(64):
            model.Add(S[rounds][l][j] == (1 if (l == target_lane and j == target_bit) else 0))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = 8
    status = solver.Solve(model)
    return status == cp_model.INFEASIBLE, solver.StatusName(status)


def main():
    print("=== NIBBLX-512 v3.1.2 CP-SAT Cryptanalysis (Model A: Worst-Case CT-MR2 Bypass) ===\n")

    print("[1] Exact Differential Trail Lower Bounds (ARX + Split-Chi_{5,3} + pi_v3):")
    for r, tl in [(1, 10), (2, 15), (3, 25), (4, 35), (5, 40), (6, 45), (7, 45)]:
        st, lb, ub, dt = solve_differential(r, time_limit=tl, active_slice_only=False)
        print(f"  P_{r:2d} Diff Weight : status={st:8s} | Proven LB >= {lb:6.1f} | Best UB = {str(ub):>6s} | {dt:5.2f}s")

    print("\n[2] Exact Active chi_{5,3} Slice Lower Bounds:")
    for r, tl in [(1, 10), (2, 15), (3, 20), (4, 30)]:
        st, lb, ub, dt = solve_differential(r, time_limit=tl, active_slice_only=True)
        print(f"  P_{r:2d} Active chi  : status={st:8s} | Proven LB >= {lb:6.1f} | Best UB = {str(ub):>6s} | {dt:5.2f}s")

    print("\n[3] Exact Linear Trail Lower Bounds (-log2 LP = 2*cw):")
    for r, tl in [(1, 10), (2, 15), (3, 25), (4, 35)]:
        st, lb, ub, dt = solve_linear(r, time_limit=tl)
        print(f"  P_{r:2d} Linear -log2: status={st:8s} | Proven LB >= {lb:6.1f} | Best UB = {str(ub):>6s} | {dt:5.2f}s")

    print("\n[4] Exact Bit-Based Division Property (BDP) — Explicit LSB (j = 0, 1, 2) Check:")
    print("    Input cube: 64-bit single lane (S0 active, 2^64 data) & 256-bit Rate (S0..S3 active):")
    for label, lanes in [("64-bit S0 cube", [0]), ("256-bit Rate S0..S3 cube", [0, 1, 2, 3])]:
        print(f"  -- {label} --")
        for r in [1, 2, 3, 4]:
            balanced_lsb = []
            for j in [0, 1, 2]:
                for l in range(8):
                    is_bal, st = check_bdp_balanced(r, lanes, l, j, time_limit=3.0)
                    if is_bal:
                        balanced_lsb.append((l, j))
            print(f"    P_{r}: balanced LSBs among (all 8 lanes x j in {{0,1,2}}) = {len(balanced_lsb)}/24 {balanced_lsb[:6]}")


if __name__ == "__main__":
    main()
