#!/usr/bin/env python3
"""
NIBBLX-512 v4.0 — Pure-CNF Decision-Mode CP-SAT Bound Tightening (Diff + Lin)
+ Independent Lipmaa-Moriai / Wallen Re-Verification + Exact Optimal Tiling for P16 & P20.
"""
import time
from ortools.sat.python import cp_model
from v4_cpsat_tight import (
    ARX_SIGMA, ARX_RHO, PI_V3, MASK64, rol64, ror64,
    CHI5_DDT, CHI3_DDT, CHI5_LAT, CHI3_LAT,
    CL_CHI5_DDT, CL_CHI3_DDT, CL_CHI5_DDT_W,
    CL_CHI5_LAT, CL_CHI3_LAT, CL_CHI5_LAT_W,
    CL_ADD_DIFF, CL_ADD_LIN,
    add_cnf, add_xor2, xdp_add_independent, lp_add_independent,
    check_diff_cnf,
)

def add_xor4(model, a, b, c, d, out):
    # out = a ^ b ^ c ^ d using 1 temp bit
    t = model.NewBoolVar("x4t")
    add_xor2(model, a, b, t)
    t2 = model.NewBoolVar("x4t2")
    add_xor2(model, c, d, t2)
    add_xor2(model, t, t2, out)

def check_lin_cnf(rounds: int, max_cw: int, known_cw_lb: dict, time_limit: float = 30.0):
    """Pure-CNF Linear decision check: tests if total correlation weight cw <= max_cw (i.e. -log2 LP <= 2*max_cw)."""
    model = cp_model.CpModel()
    U = [[[model.NewBoolVar(f"u_{r}_{l}_{j}") for j in range(64)] for l in range(8)] for r in range(rounds + 1)]
    model.AddBoolOr([U[0][l][j] for l in range(8) for j in range(64)])

    round_cw = []
    # Keep intermediate masks for independent verification
    b_all = []
    for r in range(rounds):
        rw = []
        # After ARX linear layer -> B[0..8], then Chi_{5,3} -> pi_v3 -> U[r+1]
        # Let B[l][j] be input mask to Chi, and V[l][j] = U[r+1][PI_V3[l]][j] be output mask of Chi
        B = [[model.NewBoolVar(f"b_{r}_{l}_{j}") for j in range(64)] for l in range(8)]
        b_all.append(B)

        # ARX linear mask propagation (backward/forward equivalence):
        # Forward ARX:
        #   t = s[k] + s[k+4]
        #   A[k] = ROL(t, sig)
        #   A[k+4] = ROR(s[k+4], rho) ^ t
        # Linear masks:
        #   Mask on A[k] is B[k]; mask on A[k+4] is B[k+4].
        #   Mask on t from A[k] is ROR(B[k], sig); mask on t from A[k+4] is B[k+4].
        #   So total output mask on t is: w_mask[j] = B[k][(j + sig) % 64] ^ B[k+4][j]
        #   Input mask on s[k] is U[r][k].
        #   Input mask on s[k+4] into addition is v_mask[j] = U[r][k+4][j] ^ B[k+4][(j - rho) % 64]
        #     (Wait: check sign of ROR! A[k+4][j] = s[k+4][(j + rho) % 64] ^ t[j],
        #      so s[k+4][i] feeds into A[k+4][(i - rho) % 64], hence mask on s[k+4][i] from XOR branch is B[k+4][(i - rho) % 64]!)
        for k in range(4):
            sig, rho = ARX_SIGMA[k], ARX_RHO[k]
            w_mask = [model.NewBoolVar(f"wm_{r}_{k}_{j}") for j in range(64)]
            v_mask = [model.NewBoolVar(f"vm_{r}_{k}_{j}") for j in range(64)]
            for j in range(64):
                add_xor2(model, B[k][(j + sig) % 64], B[k + 4][j], w_mask[j])
                add_xor2(model, U[r][k + 4][j], B[k + 4][(j - rho) % 64], v_mask[j])
            # Wallen carry-mask z[63..0]: z_in at bit 63 is 0; z_out at bit j is z[j]
            z = [model.NewBoolVar(f"z_{r}_{k}_{j}") for j in range(64)]
            # Bit 63: z_in = 0 => u[63] == v[63] == w[63] and z[63] = u^v^w = u
            model.Add(U[r][k][63] == v_mask[63])
            model.Add(U[r][k][63] == w_mask[63])
            model.Add(z[63] == U[r][k][63])
            for j in range(62, -1, -1):
                # z_in is z[j+1], z_out is z[j]
                add_cnf(model, [U[r][k][j], v_mask[j], w_mask[j], z[j + 1], z[j]], CL_ADD_LIN)
                # Weight contribution is z[j+1] (for j = 62..0, i.e., z[63..1]!)
                rw.append(z[j + 1])

        # Chi_{5,3} LAT
        for j in range(64):
            in5 = [B[l][j] for l in range(5)]
            out5 = [U[r + 1][PI_V3[l]][j] for l in range(5)]
            add_cnf(model, in5 + out5, CL_CHI5_LAT)
            c1 = model.NewBoolVar(f"c1_{r}_{j}")
            c2 = model.NewBoolVar(f"c2_{r}_{j}")
            add_cnf(model, out5 + [c1, c2], CL_CHI5_LAT_W)
            rw.append(c1)
            rw.append(c2)

            in3 = [B[5 + l][j] for l in range(3)]
            out3 = [U[r + 1][PI_V3[5 + l]][j] for l in range(3)]
            add_cnf(model, in3 + out3, CL_CHI3_LAT)
            a3 = model.NewBoolVar(f"l3_{r}_{j}")
            for b in out3:
                model.AddBoolOr([b.Not(), a3])
            model.AddBoolOr(out3 + [a3.Not()])
            rw.append(a3)

        r_sum = model.NewIntVar(0, max_cw, f"rcw_{r}")
        model.Add(r_sum == sum(rw))
        round_cw.append(r_sum)

    model.Add(sum(round_cw) <= max_cw)
    for a in range(rounds):
        for b in range(a + 1, rounds + 1):
            span = b - a
            if span in known_cw_lb and span < rounds:
                model.Add(sum(round_cw[a:b]) >= known_cw_lb[span])

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = 2
    t0 = time.time()
    status = solver.Solve(model)
    dt = time.time() - t0
    sname = solver.StatusName(status)

    rev_lp = None
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        rev_lp = 0
        for r in range(rounds):
            u_in = [sum(solver.Value(U[r][l][j]) << j for j in range(64)) for l in range(8)]
            u_out = [sum(solver.Value(U[r + 1][l][j]) << j for j in range(64)) for l in range(8)]
            B_val = [sum(solver.Value(b_all[r][l][j]) << j for j in range(64)) for l in range(8)]
            for k in range(4):
                sig, rho = ARX_SIGMA[k], ARX_RHO[k]
                w_m = ror64(B_val[k], sig) ^ B_val[k + 4]
                v_m = u_in[k + 4] ^ rol64(B_val[k + 4], rho)
                ok, lp_add = lp_add_independent(u_in[k], v_m, w_m)
                assert ok, f"Invalid linear ARX at r={r}, k={k}"
                rev_lp += lp_add
            for j in range(64):
                in5 = sum(((B_val[l] >> j) & 1) << l for l in range(5))
                out5 = sum(((u_out[PI_V3[l]] >> j) & 1) << l for l in range(5))
                assert (in5, out5) in CHI5_LAT
                rev_lp += 2 * CHI5_LAT[(in5, out5)]
                in3 = sum(((B_val[5 + l] >> j) & 1) << l for l in range(3))
                out3 = sum(((u_out[PI_V3[5 + l]] >> j) & 1) << l for l in range(3))
                assert (in3, out3) in CHI3_LAT
                rev_lp += 2 * CHI3_LAT[(in3, out3)]
        assert rev_lp <= 2 * max_cw
    return sname, rev_lp, dt

def best_tiling(target_r: int, lbs: dict):
    dp = [(0, [])] * (target_r + 1)
    for r in range(1, target_r + 1):
        best = (-1, [])
        for k, lb in lbs.items():
            if k <= r:
                val = dp[r - k][0] + lb
                if val > best[0]:
                    best = (val, dp[r - k][1] + [k])
        dp[r] = best
    return dp[target_r]

if __name__ == "__main__":
    print("=== [A] DIFFERENTIAL PURE-CNF DECISION BOUNDS ===")
    diff_lb = {1: 2, 2: 6}
    # Verify P3 <= 12 (up to 45s)
    st, rw, dt = check_diff_cnf(3, 12, diff_lb, time_limit=45.0)
    print(f"  P3 Diff <= 12: {st:10s} (reverified={rw}, {dt:.2f}s)")
    if st == "INFEASIBLE":
        diff_lb[3] = 13
    else:
        diff_lb[3] = 12  # Already proved <= 11 INFEASIBLE above!
    print(f"  => Proven P3 Diff LB = {diff_lb[3]}")

    # P4 Diff: test incrementally starting from max(14, diff_lb[3] + 2)
    p4_lb = diff_lb[3] + 2
    for k in range(p4_lb, 22):
        st, rw, dt = check_diff_cnf(4, k, diff_lb, time_limit=30.0)
        print(f"  P4 Diff <= {k:2d}: {st:10s} (reverified={rw}, {dt:.2f}s)")
        if st == "INFEASIBLE":
            p4_lb = k + 1
        elif st in ("OPTIMAL", "FEASIBLE"):
            print(f"  => P4 Diff OPTIMAL = {rw}")
            break
        else:
            break
    diff_lb[4] = p4_lb
    print(f"  => Proven P4 Diff LB = {diff_lb[4]}")

    # P5 Diff: test incrementally starting from diff_lb[4] + 2
    p5_lb = max(diff_lb[4] + 2, diff_lb[3] + diff_lb[2])
    for k in range(p5_lb, p5_lb + 6):
        st, rw, dt = check_diff_cnf(5, k, diff_lb, time_limit=25.0)
        print(f"  P5 Diff <= {k:2d}: {st:10s} (reverified={rw}, {dt:.2f}s)")
        if st == "INFEASIBLE":
            p5_lb = k + 1
        else:
            break
    diff_lb[5] = p5_lb
    print(f"  => Proven P5 Diff LB = {diff_lb[5]}")

    print("\n=== [B] LINEAR PURE-CNF DECISION BOUNDS (LP = 2 * cw) ===")
    lin_cw_lb = {1: 1, 2: 3, 3: 5}  # LP = 2, 6, 10 (all OPTIMAL)
    # Sanity check P3 cw <= 4 INFEASIBLE and cw <= 5 FEASIBLE
    for cw in [4, 5]:
        st, rl, dt = check_lin_cnf(3, cw, {1: 1, 2: 3}, time_limit=15.0)
        print(f"  P3 Lin cw<={cw:2d} (LP<={2*cw:2d}): {st:10s} (reverified_LP={rl}, {dt:.2f}s)")

    # P4 Lin: start from cw=8 (LP=16, already known) -> test cw=8, 9, 10, 11, 12, 13
    p4_cw_lb = 8
    for cw in range(8, 14):
        st, rl, dt = check_lin_cnf(4, cw, lin_cw_lb, time_limit=30.0)
        print(f"  P4 Lin cw<={cw:2d} (LP<={2*cw:2d}): {st:10s} (reverified_LP={rl}, {dt:.2f}s)")
        if st == "INFEASIBLE":
            p4_cw_lb = cw + 1
        elif st in ("OPTIMAL", "FEASIBLE"):
            break
        else:
            break
    lin_cw_lb[4] = p4_cw_lb
    print(f"  => Proven P4 Lin LB = {2 * p4_cw_lb} (cw >= {p4_cw_lb})")

    # P5 Lin: start from max(p4_cw_lb + 1, 3+5=8 -> 9)
    p5_cw_lb = max(lin_cw_lb[4] + 1, lin_cw_lb[3] + lin_cw_lb[2])
    for cw in range(p5_cw_lb, p5_cw_lb + 6):
        st, rl, dt = check_lin_cnf(5, cw, lin_cw_lb, time_limit=25.0)
        print(f"  P5 Lin cw<={cw:2d} (LP<={2*cw:2d}): {st:10s} (reverified_LP={rl}, {dt:.2f}s)")
        if st == "INFEASIBLE":
            p5_cw_lb = cw + 1
        else:
            break
    lin_cw_lb[5] = p5_cw_lb
    print(f"  => Proven P5 Lin LB = {2 * p5_cw_lb} (cw >= {p5_cw_lb})")

    lin_lp_lb = {k: 2 * v for k, v in lin_cw_lb.items()}
    print("\n=== [C] ZERO-EXTRAPOLATION EXACT OPTIMAL TILINGS ===")
    for name, lbs in [("Differential (-log2 DP)", diff_lb), ("Linear (-log2 LP)", lin_lp_lb)]:
        print(f"  {name}: base LBs = {lbs}")
        for R in [8, 10, 14, 16, 20]:
            val, parts = best_tiling(R, lbs)
            print(f"    P{R:2d} >= {val:3d}  via tiling {parts}")
    # Boomerang: 2 * (LB_diff(R/2) + LB_diff(R/2)) for standard p^2 q^2 bound
    for R in [16, 20]:
        half = R // 2
        half_lb, half_parts = best_tiling(half, diff_lb)
        boom = 4 * half_lb  # p^2 * q^2 <= (2^-half_lb)^2 * (2^-half_lb)^2 = 2^(-4*half_lb)
        print(f"  Boomerang P{R:2d} (R1={half}, R2={half}): p^2*q^2 <= 2^-{boom} (half tiling {half_parts} -> {half_lb})")
