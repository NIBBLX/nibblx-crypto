#!/usr/bin/env python3
"""
GAP 1: Tighter Machine-Verified CP-SAT Bounds (Matsui Branch-and-Bound Cuts)
       + Independent Trail De-Calculation & Cross-Verification
"""

import time
from ortools.sat.python import cp_model

ARX_SIGMA = [7, 13, 29, 43]
ARX_RHO = [19, 27, 41, 53]
PI_V3 = [5, 6, 7, 0, 2, 1, 4, 3]


def chi_eval(x: int, n: int) -> int:
    y = 0
    for i in range(n):
        xi = (x >> i) & 1
        x1 = (x >> ((i + 1) % n)) & 1
        x2 = (x >> ((i + 2) % n)) & 1
        y |= (xi ^ ((1 ^ x1) & x2)) << i
    return y


def build_chi_ddt(n: int):
    tuples = []
    lookup = {}
    size = 1 << n
    for dx in range(size):
        counts = {}
        for x in range(size):
            dy = chi_eval(x, n) ^ chi_eval(x ^ dx, n)
            counts[dy] = counts.get(dy, 0) + 1
        for dy, cnt in counts.items():
            w = n - (cnt.bit_length() - 1)
            lookup[(dx, dy)] = w
            row = [(dx >> i) & 1 for i in range(n)] + [(dy >> i) & 1 for i in range(n)] + [w]
            tuples.append(row)
    return tuples, lookup


def build_chi_lat(n: int):
    tuples = []
    lookup = {}
    size = 1 << n
    y_tab = [chi_eval(x, n) for x in range(size)]
    for u in range(size):
        for v in range(size):
            corr = 0
            for x in range(size):
                p = bin((u & x) ^ (v & y_tab[x])).count("1") & 1
                corr += -1 if p else 1
            if corr != 0:
                cw = n - (abs(corr).bit_length() - 1)
                lookup[(u, v)] = cw
                row = [(u >> i) & 1 for i in range(n)] + [(v >> i) & 1 for i in range(n)] + [cw]
                tuples.append(row)
    return tuples, lookup


CHI5_DDT, CHI5_DDT_MAP = build_chi_ddt(5)
CHI3_DDT, CHI3_DDT_MAP = build_chi_ddt(3)
CHI5_LAT, CHI5_LAT_MAP = build_chi_lat(5)
CHI3_LAT, CHI3_LAT_MAP = build_chi_lat(3)

XOR2 = [[a, b, a ^ b] for a in (0, 1) for b in (0, 1)]
XOR4 = [
    [a, b, c, d, a ^ b ^ c ^ d]
    for a in (0, 1) for b in (0, 1) for c in (0, 1) for d in (0, 1)
]
ADD_LIN_BIT = [
    [u, v, w, z]
    for u in (0, 1) for v in (0, 1) for w in (0, 1) for z in (0, 1)
    if not (z == 0 and not (u == v == w))
]


def add_fu_diff_constraints(model, a, b, g, w_vars):
    """Exact Fu et al. (ASIACRYPT 2016) linear H-representation for 64-bit modular addition."""
    # LSB parity: a[0] ^ b[0] ^ g[0] == 0
    d0 = model.NewBoolVar("d0")
    model.Add(a[0] + b[0] + g[0] - 2 * d0 == 0)
    for i in range(63):
        wi = w_vars[i]
        # Weight indicator wi = 1 - eq(a[i], b[i], g[i])
        model.Add(a[i] - b[i] + wi >= 0)
        model.Add(b[i] - g[i] + wi >= 0)
        model.Add(g[i] - a[i] + wi >= 0)
        model.Add(a[i] + b[i] + g[i] - wi >= 0)
        model.Add(a[i] + b[i] + g[i] + wi <= 3)
        # 8 carry-consistency facet cuts between bit i and bit i+1
        ai, bi, gi = a[i], b[i], g[i]
        a1, b1, g1 = a[i + 1], b[i + 1], g[i + 1]
        model.Add(ai + bi + gi - a1 + b1 + g1 >= 0)
        model.Add(ai + bi + gi + a1 - b1 + g1 >= 0)
        model.Add(ai + bi + gi + a1 + b1 - g1 >= 0)
        model.Add(ai + bi + gi - a1 - b1 - g1 >= -2)
        model.Add(-ai - bi - gi + a1 + b1 + g1 >= -2)
        model.Add(-ai - bi - gi - a1 - b1 + g1 >= -4)
        model.Add(-ai - bi - gi - a1 + b1 - g1 >= -4)
        model.Add(-ai - bi - gi + a1 - b1 - g1 >= -4)


def xdp_add_independent(alpha: int, beta: int, gamma: int):
    """Independent Lipmaa-Moriai xdp+ verifier. Returns (valid, weight)."""
    mask64 = (1 << 64) - 1
    if ((alpha ^ beta ^ gamma) & 1) != 0:
        return False, -1
    eq_shl = ((~(alpha << 1) ^ (beta << 1)) & (~(alpha << 1) ^ (gamma << 1))) & mask64
    cond = eq_shl & (alpha ^ beta ^ gamma ^ ((beta << 1) & mask64))
    if cond != 0:
        return False, -1
    eq = ((~alpha ^ beta) & (~alpha ^ gamma)) & ((1 << 63) - 1)
    w = 63 - bin(eq).count("1")
    return True, w


def lp_add_independent(u: int, v: int, w: int):
    """Independent Wallen linear modular addition verifier. Returns (valid, 2*cw)."""
    z = 0
    wt_z = 0
    for i in range(63, -1, -1):
        ui = (u >> i) & 1
        vi = (v >> i) & 1
        wi = (w >> i) & 1
        if z == 0 and not (ui == vi == wi):
            return False, -1
        if i < 63:
            wt_z += z
        z = z ^ ui ^ vi ^ wi
    return True, 2 * wt_z


def rol64(x: int, r: int) -> int:
    return ((x << r) | (x >> (64 - r))) & ((1 << 64) - 1)


def ror64(x: int, r: int) -> int:
    return ((x >> r) | (x << (64 - r))) & ((1 << 64) - 1)


def solve_diff_matsui(rounds: int, known_lb: dict, time_limit: float = 40.0):
    """CP-SAT Differential search using Fu et al. linear cuts + Matsui sub-window lower-bound cuts."""
    model = cp_model.CpModel()
    S = [
        [[model.NewBoolVar(f"s_{r}_{l}_{j}") for j in range(64)] for l in range(8)]
        for r in range(rounds + 1)
    ]
    model.Add(sum(S[0][l][j] for l in range(8) for j in range(64)) >= 1)

    round_weights = []
    t_vars_all = []
    for r in range(rounds):
        rw = []
        A = [[None] * 64 for _ in range(8)]
        t_r = []
        for k in range(4):
            t = [model.NewBoolVar(f"t_{r}_{k}_{j}") for j in range(64)]
            t_r.append(t)
            w_add = [model.NewBoolVar(f"wa_{r}_{k}_{j}") for j in range(63)]
            add_fu_diff_constraints(model, S[r][k], S[r][k + 4], t, w_add)
            rw.extend(w_add)
            sig = ARX_SIGMA[k]
            rho = ARX_RHO[k]
            for j in range(64):
                A[k][(j + sig) % 64] = t[j]
            for j in range(64):
                ob = model.NewBoolVar(f"ax_{r}_{k}_{j}")
                a_in = S[r][k + 4][(j + rho) % 64]
                b_in = t[j]
                model.Add(a_in + b_in - ob >= 0)
                model.Add(a_in - b_in + ob >= 0)
                model.Add(-a_in + b_in + ob >= 0)
                model.Add(a_in + b_in + ob <= 2)
                A[k + 4][j] = ob
        t_vars_all.append(t_r)

        for j in range(64):
            w5 = model.NewIntVar(0, 4, f"w5_{r}_{j}")
            out5 = [S[r + 1][PI_V3[l]][j] for l in range(5)]
            model.AddAllowedAssignments([A[l][j] for l in range(5)] + out5 + [w5], CHI5_DDT)
            rw.append(w5)

            w3 = model.NewIntVar(0, 2, f"w3_{r}_{j}")
            out3 = [S[r + 1][PI_V3[5 + l]][j] for l in range(3)]
            model.AddAllowedAssignments([A[5 + l][j] for l in range(3)] + out3 + [w3], CHI3_DDT)
            rw.append(w3)

        r_sum = model.NewIntVar(0, 1024, f"rsum_{r}")
        model.Add(r_sum == sum(rw))
        round_weights.append(r_sum)

    # Matsui exact sub-window lower-bound cuts for every contiguous span [a, b)
    for a in range(rounds):
        for b in range(a + 1, rounds + 1):
            span = b - a
            if span in known_lb and span < rounds:
                model.Add(sum(round_weights[a:b]) >= known_lb[span])

    total_w = sum(round_weights)
    model.Minimize(total_w)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = 8
    t0 = time.time()
    status = solver.Solve(model)
    dt = time.time() - t0
    sname = solver.StatusName(status)
    lb = int(round(solver.BestObjectiveBound()))
    ub = int(round(solver.ObjectiveValue())) if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None

    # Independent De-Calculation & Trail Verification
    reverified_w = None
    if ub is not None:
        reverified_w = 0
        for r in range(rounds):
            s_in = [sum(solver.Value(S[r][l][j]) << j for j in range(64)) for l in range(8)]
            s_out = [sum(solver.Value(S[r + 1][l][j]) << j for j in range(64)) for l in range(8)]
            A_val = [0] * 8
            for k in range(4):
                tk = sum(solver.Value(t_vars_all[r][k][j]) << j for j in range(64))
                ok, wa = xdp_add_independent(s_in[k], s_in[k + 4], tk)
                assert ok, f"Invalid ARX diff at r={r}, k={k}!"
                reverified_w += wa
                A_val[k] = rol64(tk, ARX_SIGMA[k])
                A_val[k + 4] = ror64(s_in[k + 4], ARX_RHO[k]) ^ tk
            for j in range(64):
                dx5 = sum(((A_val[l] >> j) & 1) << l for l in range(5))
                dy5 = sum(((s_out[PI_V3[l]] >> j) & 1) << l for l in range(5))
                assert (dx5, dy5) in CHI5_DDT_MAP, f"Invalid chi5 diff at r={r}, j={j}!"
                reverified_w += CHI5_DDT_MAP[(dx5, dy5)]
                dx3 = sum(((A_val[5 + l] >> j) & 1) << l for l in range(3))
                dy3 = sum(((s_out[PI_V3[5 + l]] >> j) & 1) << l for l in range(3))
                assert (dx3, dy3) in CHI3_DDT_MAP, f"Invalid chi3 diff at r={r}, j={j}!"
                reverified_w += CHI3_DDT_MAP[(dx3, dy3)]
        assert reverified_w == ub, f"Mismatch: solver UB={ub} vs independent={reverified_w}"

    return sname, lb, ub, reverified_w, dt


def solve_lin_matsui(rounds: int, known_lb: dict, time_limit: float = 40.0):
    """CP-SAT Linear search using Wallen carry-mask + Matsui sub-window lower-bound cuts."""
    model = cp_model.CpModel()
    U = [
        [[model.NewBoolVar(f"u_{r}_{l}_{j}") for j in range(64)] for l in range(8)]
        for r in range(rounds + 1)
    ]
    model.Add(sum(U[0][l][j] for l in range(8) for j in range(64)) >= 1)

    round_weights = []
    ma_all = []
    for r in range(rounds):
        rw = []
        MA = [[model.NewBoolVar(f"ma_{r}_{l}_{j}") for j in range(64)] for l in range(8)]
        ma_all.append(MA)
        for k in range(4):
            sig = ARX_SIGMA[k]
            rho = ARX_RHO[k]
            mt = [model.NewBoolVar(f"mt_{r}_{k}_{j}") for j in range(64)]
            my = [model.NewBoolVar(f"my_{r}_{k}_{j}") for j in range(64)]
            mx = U[r][k]
            for j in range(64):
                a1, b1, c1 = MA[k][(j + sig) % 64], MA[k + 4][j], mt[j]
                model.Add(a1 + b1 - c1 >= 0)
                model.Add(a1 - b1 + c1 >= 0)
                model.Add(-a1 + b1 + c1 >= 0)
                model.Add(a1 + b1 + c1 <= 2)
                a2, b2, c2 = U[r][k + 4][j], MA[k + 4][(j - rho) % 64], my[j]
                model.Add(a2 + b2 - c2 >= 0)
                model.Add(a2 - b2 + c2 >= 0)
                model.Add(-a2 + b2 + c2 >= 0)
                model.Add(a2 + b2 + c2 <= 2)
            z = [model.NewBoolVar(f"z_{r}_{k}_{j}") for j in range(64)]
            model.Add(z[63] == 0)
            for j in range(62, -1, -1):
                model.AddAllowedAssignments([z[j + 1], mx[j + 1], my[j + 1], mt[j + 1], z[j]], XOR4)
                rw.append(2 * z[j])
            for j in range(64):
                model.AddAllowedAssignments([mx[j], my[j], mt[j], z[j]], ADD_LIN_BIT)

        for j in range(64):
            cw5 = model.NewIntVar(0, 2, f"cw5_{r}_{j}")
            out5 = [U[r + 1][PI_V3[l]][j] for l in range(5)]
            model.AddAllowedAssignments([MA[l][j] for l in range(5)] + out5 + [cw5], CHI5_LAT)
            rw.append(2 * cw5)

            cw3 = model.NewIntVar(0, 1, f"cw3_{r}_{j}")
            out3 = [U[r + 1][PI_V3[5 + l]][j] for l in range(3)]
            model.AddAllowedAssignments([MA[5 + l][j] for l in range(3)] + out3 + [cw3], CHI3_LAT)
            rw.append(2 * cw3)

        r_sum = model.NewIntVar(0, 1024, f"lrsum_{r}")
        model.Add(r_sum == sum(rw))
        round_weights.append(r_sum)

    for a in range(rounds):
        for b in range(a + 1, rounds + 1):
            span = b - a
            if span in known_lb and span < rounds:
                model.Add(sum(round_weights[a:b]) >= known_lb[span])

    model.Minimize(sum(round_weights))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = 8
    t0 = time.time()
    status = solver.Solve(model)
    dt = time.time() - t0
    sname = solver.StatusName(status)
    lb = int(round(solver.BestObjectiveBound()))
    ub = int(round(solver.ObjectiveValue())) if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None

    # Independent De-Calculation & Linear Trail Verification
    reverified_w = None
    if ub is not None:
        reverified_w = 0
        for r in range(rounds):
            u_in = [sum(solver.Value(U[r][l][j]) << j for j in range(64)) for l in range(8)]
            ma_val = [sum(solver.Value(ma_all[r][l][j]) << j for j in range(64)) for l in range(8)]
            u_out = [sum(solver.Value(U[r + 1][l][j]) << j for j in range(64)) for l in range(8)]
            for k in range(4):
                mt_v = ror64(ma_val[k], ARX_SIGMA[k]) ^ ma_val[k + 4]
                my_v = u_in[k + 4] ^ rol64(ma_val[k + 4], ARX_RHO[k])
                ok, wl = lp_add_independent(u_in[k], my_v, mt_v)
                assert ok, f"Invalid ARX linear mask at r={r}, k={k}!"
                reverified_w += wl
            for j in range(64):
                u5 = sum(((ma_val[l] >> j) & 1) << l for l in range(5))
                v5 = sum(((u_out[PI_V3[l]] >> j) & 1) << l for l in range(5))
                assert (u5, v5) in CHI5_LAT_MAP, f"Invalid chi5 linear mask at r={r}, j={j}!"
                reverified_w += 2 * CHI5_LAT_MAP[(u5, v5)]
                u3 = sum(((ma_val[5 + l] >> j) & 1) << l for l in range(3))
                v3 = sum(((u_out[PI_V3[5 + l]] >> j) & 1) << l for l in range(3))
                assert (u3, v3) in CHI3_LAT_MAP, f"Invalid chi3 linear mask at r={r}, j={j}!"
                reverified_w += 2 * CHI3_LAT_MAP[(u3, v3)]
        assert reverified_w == ub, f"Linear mismatch: solver UB={ub} vs independent={reverified_w}"

    return sname, lb, ub, reverified_w, dt


def main():
    print("=== GAP 1: Matsui-Cut CP-SAT Bounds + Independent Trail Re-Verification ===\n")
    diff_lb = {}
    print("[A] Differential Bounds (Fu et al. H-rep + chi_{5,3} DDT + Matsui Cuts):")
    for r, tl in [(1, 15), (2, 30), (3, 45), (4, 60), (5, 45), (6, 45), (7, 45)]:
        st, lb, ub, rv, dt = solve_diff_matsui(r, diff_lb, time_limit=tl)
        diff_lb[r] = lb
        print(f"  P_{r:2d} Diff : {st:8s} | Proven LB >= {lb:3d} | Best UB = {str(ub):>4s} | IndepVerify = {str(rv):>4s} | {dt:5.2f}s")

    print("\n[B] Linear Bounds (Wallen ARX + chi_{5,3} LAT + Matsui Cuts):")
    lin_lb = {}
    for r, tl in [(1, 15), (2, 25), (3, 40), (4, 60), (5, 45), (6, 45)]:
        st, lb, ub, rv, dt = solve_lin_matsui(r, lin_lb, time_limit=tl)
        lin_lb[r] = lb
        print(f"  P_{r:2d} Lin  : {st:8s} | Proven LB >= {lb:3d} | Best UB = {str(ub):>4s} | IndepVerify = {str(rv):>4s} | {dt:5.2f}s")

    # Compute exact optimal tiling for P_14 and P_16 from proven LB table
    def best_tile(n, tbl):
        dp = [0] * (n + 1)
        choice = [None] * (n + 1)
        for i in range(1, n + 1):
            for k, v in tbl.items():
                if k <= i and dp[i - k] + v > dp[i]:
                    dp[i] = dp[i - k] + v
                    choice[i] = k
        parts = []
        cur = n
        while cur > 0 and choice[cur]:
            parts.append(choice[cur])
            cur -= choice[cur]
        return dp[n], parts

    d14, dp14 = best_tile(14, diff_lb)
    d16, dp16 = best_tile(16, diff_lb)
    l14, lp14 = best_tile(14, lin_lb)
    l16, lp16 = best_tile(16, lin_lb)
    print(f"\n[C] Exact Mathematically Proven Tiled Lower Bounds (Model A, Zero Extrapolation):")
    print(f"  Diff P_14 >= {d14} (tiling {dp14}) | Diff P_16 >= {d16} (tiling {dp16})")
    print(f"  Lin  P_14 >= {l14} (tiling {lp14}) | Lin  P_16 >= {l16} (tiling {lp16})")


if __name__ == "__main__":
    main()
