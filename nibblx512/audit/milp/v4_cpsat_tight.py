#!/usr/bin/env python3
"""
NIBBLX-512 v4.0 — Pure-CNF Decision-Mode CP-SAT Solver + Independent Verifier
Zero auxiliary table variables: exact Quine-McCluskey prime-implicant CNF for chi_5 & chi_3.
"""
import time
from ortools.sat.python import cp_model

ARX_SIGMA = [7, 13, 29, 43]
ARX_RHO = [19, 27, 41, 53]
PI_V3 = [5, 6, 7, 0, 2, 1, 4, 3]
MASK64 = (1 << 64) - 1

def rol64(x, r):
    return ((x << r) | (x >> (64 - r))) & MASK64

def ror64(x, r):
    return ((x >> r) | (x << (64 - r))) & MASK64

def chi_eval(x: int, n: int) -> int:
    y = 0
    for i in range(n):
        xi = (x >> i) & 1
        x1 = (x >> ((i + 1) % n)) & 1
        x2 = (x >> ((i + 2) % n)) & 1
        y |= (xi ^ ((1 ^ x1) & x2)) << i
    return y

def build_chi_ddt(n: int):
    lookup = {}
    size = 1 << n
    for dx in range(size):
        counts = {}
        for x in range(size):
            dy = chi_eval(x, n) ^ chi_eval(x ^ dx, n)
            counts[dy] = counts.get(dy, 0) + 1
        for dy, cnt in counts.items():
            lookup[(dx, dy)] = n - (cnt.bit_length() - 1)
    return lookup

def build_chi_lat(n: int):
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
                lookup[(u, v)] = n - (abs(corr).bit_length() - 1)
    return lookup

def minimize_forbidden_cnf(n_vars: int, allowed_set: set):
    forbidden = [m for m in range(1 << n_vars) if m not in allowed_set]
    cubes = set((m, (1 << n_vars) - 1) for m in forbidden)
    primes = set()
    while cubes:
        next_cubes = set()
        used = set()
        groups = {}
        for c in cubes:
            key = (c[1], bin(c[0] & c[1]).count("1"))
            groups.setdefault(key, []).append(c)
        for (mask, pc), grp in groups.items():
            grp2 = groups.get((mask, pc + 1), [])
            for v1, _ in grp:
                for v2, _ in grp2:
                    diff = (v1 ^ v2) & mask
                    if diff and (diff & (diff - 1)) == 0:
                        next_cubes.add((v1 & ~diff, mask & ~diff))
                        used.add((v1, mask))
                        used.add((v2, mask))
        for c in cubes:
            if c not in used:
                primes.add(c)
        cubes = next_cubes

    uncovered = set(forbidden)
    prime_cov = [(val, mask, {m for m in uncovered if (m & mask) == val}) for val, mask in primes]
    chosen = []
    while uncovered:
        best = max(prime_cov, key=lambda x: len(x[2] & uncovered))
        chosen.append((best[0], best[1]))
        uncovered -= best[2]

    clauses = []
    for val, mask in chosen:
        cl = [(i, 1 - ((val >> i) & 1)) for i in range(n_vars) if (mask >> i) & 1]
        clauses.append(cl)
    # Exhaustive verification
    for m in range(1 << n_vars):
        ok = all(any(((m >> idx) & 1) == req for idx, req in cl) for cl in clauses)
        assert ok == (m in allowed_set)
    return clauses

CHI5_DDT = build_chi_ddt(5)
CHI3_DDT = build_chi_ddt(3)
CHI5_LAT = build_chi_lat(5)
CHI3_LAT = build_chi_lat(3)

# Transition CNF clauses (no aux vars)
CL_CHI5_DDT = minimize_forbidden_cnf(10, {dx | (dy << 5) for (dx, dy) in CHI5_DDT})
CL_CHI3_DDT = minimize_forbidden_cnf(6, {dx | (dy << 3) for (dx, dy) in CHI3_DDT})
CL_CHI5_LAT = minimize_forbidden_cnf(10, {u | (v << 5) for (u, v) in CHI5_LAT})
CL_CHI3_LAT = minimize_forbidden_cnf(6, {u | (v << 3) for (u, v) in CHI3_LAT})

# Weight CNF clauses for chi5_ddt: dx (5 bits) -> (e2, e3, e4) where w5 = 2*e2 + e3 + e4
# e2 = (w >= 2), e3 = (w >= 3), e4 = (w >= 4)
dx_w5 = {dx: w for (dx, _), w in CHI5_DDT.items()}
allowed_w5 = set()
for dx in range(32):
    w = dx_w5[dx]
    e2 = 1 if w >= 2 else 0
    e3 = 1 if w >= 3 else 0
    e4 = 1 if w >= 4 else 0
    allowed_w5.add(dx | (e2 << 5) | (e3 << 6) | (e4 << 7))
CL_CHI5_DDT_W = minimize_forbidden_cnf(8, allowed_w5)

# Weight CNF clauses for chi5_lat: v (5 bits) -> (c1, c2) where cw = c1 + c2 (c1=(cw>=1), c2=(cw>=2))
v_cw5 = {v: cw for (_, v), cw in CHI5_LAT.items()}
allowed_cw5 = set()
for v in range(32):
    cw = v_cw5[v]
    c1 = 1 if cw >= 1 else 0
    c2 = 1 if cw >= 2 else 0
    allowed_cw5.add(v | (c1 << 5) | (c2 << 6))
CL_CHI5_LAT_W = minimize_forbidden_cnf(7, allowed_cw5)

# Pure CNF for 64-bit modular addition differential (a_i, b_i, g_i, a_{i+1}, b_{i+1}, g_{i+1}, w_i)
# Exact Lipmaa-Moriai bit-transition relation
def build_add_diff_cnf():
    # vars: 0:a_i, 1:b_i, 2:g_i, 3:a1, 4:b1, 5:g1, 6:w_i
    allowed = set()
    for m in range(1 << 7):
        ai, bi, gi = (m>>0)&1, (m>>1)&1, (m>>2)&1
        a1, b1, g1 = (m>>3)&1, (m>>4)&1, (m>>5)&1
        wi = (m>>6)&1
        eq = 1 if (ai == bi == gi) else 0
        if wi != (1 - eq):
            continue
        if eq == 1 and ((a1 ^ b1 ^ g1) != ai):
            continue
        allowed.add(m)
    return minimize_forbidden_cnf(7, allowed)

CL_ADD_DIFF = build_add_diff_cnf()

# Pure CNF for modular addition linear (Wallen): (u_i, v_i, w_i, z_in, z_out)
# z_in is carry-mask from bit i+1 (for i=63, z_in=0); z_out = z_in ^ u_i ^ v_i ^ w_i; valid iff not (z_in==0 and not (u==v==w))
def build_add_lin_cnf():
    allowed = set()
    for m in range(1 << 5):
        u, v, w, zin, zout = (m>>0)&1, (m>>1)&1, (m>>2)&1, (m>>3)&1, (m>>4)&1
        if zout != (zin ^ u ^ v ^ w):
            continue
        if zin == 0 and not (u == v == w):
            continue
        allowed.add(m)
    return minimize_forbidden_cnf(5, allowed)

CL_ADD_LIN = build_add_lin_cnf()

print(f"CNF sizes: CHI5_DDT={len(CL_CHI5_DDT)}+{len(CL_CHI5_DDT_W)}w, CHI3_DDT={len(CL_CHI3_DDT)}, ADD_DIFF={len(CL_ADD_DIFF)}")
print(f"CNF sizes: CHI5_LAT={len(CL_CHI5_LAT)}+{len(CL_CHI5_LAT_W)}w, CHI3_LAT={len(CL_CHI3_LAT)}, ADD_LIN={len(CL_ADD_LIN)}")

def add_cnf(model, var_list, clauses):
    for cl in clauses:
        lits = [var_list[idx] if req == 1 else var_list[idx].Not() for idx, req in cl]
        model.AddBoolOr(lits)

def add_xor2(model, a, b, c):
    model.AddBoolOr([a.Not(), b.Not(), c.Not()])
    model.AddBoolOr([a, b, c.Not()])
    model.AddBoolOr([a, b.Not(), c])
    model.AddBoolOr([a.Not(), b, c])

def xdp_add_independent(alpha: int, beta: int, gamma: int):
    if ((alpha ^ beta ^ gamma) & 1) != 0:
        return False, -1
    eq_shl = ((~(alpha << 1) ^ (beta << 1)) & (~(alpha << 1) ^ (gamma << 1))) & MASK64
    if (eq_shl & (alpha ^ beta ^ gamma ^ ((beta << 1) & MASK64))) != 0:
        return False, -1
    eq = ((~alpha ^ beta) & (~alpha ^ gamma)) & ((1 << 63) - 1)
    return True, 63 - bin(eq).count("1")

def lp_add_independent(u: int, v: int, w: int):
    z = 0
    wt_z = 0
    for i in range(63, -1, -1):
        ui, vi, wi = (u >> i) & 1, (v >> i) & 1, (w >> i) & 1
        if z == 0 and not (ui == vi == wi):
            return False, -1
        if i < 63:
            wt_z += z
        z = z ^ ui ^ vi ^ wi
    return True, 2 * wt_z

def check_diff_cnf(rounds: int, max_w: int, known_lb: dict, time_limit: float = 25.0):
    model = cp_model.CpModel()
    S = [[[model.NewBoolVar(f"s_{r}_{l}_{j}") for j in range(64)] for l in range(8)] for r in range(rounds + 1)]
    model.AddBoolOr([S[0][l][j] for l in range(8) for j in range(64)])

    round_weights = []
    t_all = []
    for r in range(rounds):
        rw = []
        A = [[None] * 64 for _ in range(8)]
        t_r = []
        for k in range(4):
            t = [model.NewBoolVar(f"t_{r}_{k}_{j}") for j in range(64)]
            t_r.append(t)
            # LSB parity: a[0] ^ b[0] ^ t[0] == 0
            add_xor2(model, S[r][k][0], S[r][k + 4][0], t[0])
            for j in range(63):
                wj = model.NewBoolVar(f"wa_{r}_{k}_{j}")
                add_cnf(model, [S[r][k][j], S[r][k + 4][j], t[j], S[r][k][j + 1], S[r][k + 4][j + 1], t[j + 1], wj], CL_ADD_DIFF)
                rw.append(wj)
            sig, rho = ARX_SIGMA[k], ARX_RHO[k]
            for j in range(64):
                A[k][(j + sig) % 64] = t[j]
            for j in range(64):
                ob = model.NewBoolVar(f"ax_{r}_{k}_{j}")
                add_xor2(model, S[r][k + 4][(j + rho) % 64], t[j], ob)
                A[k + 4][j] = ob
        t_all.append(t_r)

        for j in range(64):
            in5 = [A[l][j] for l in range(5)]
            out5 = [S[r + 1][PI_V3[l]][j] for l in range(5)]
            add_cnf(model, in5 + out5, CL_CHI5_DDT)
            e2 = model.NewBoolVar(f"e2_{r}_{j}")
            e3 = model.NewBoolVar(f"e3_{r}_{j}")
            e4 = model.NewBoolVar(f"e4_{r}_{j}")
            add_cnf(model, in5 + [e2, e3, e4], CL_CHI5_DDT_W)
            rw.append(2 * e2)
            rw.append(e3)
            rw.append(e4)

            in3 = [A[5 + l][j] for l in range(3)]
            out3 = [S[r + 1][PI_V3[5 + l]][j] for l in range(3)]
            add_cnf(model, in3 + out3, CL_CHI3_DDT)
            a3 = model.NewBoolVar(f"a3_{r}_{j}")
            for b in in3:
                model.AddBoolOr([b.Not(), a3])
            model.AddBoolOr(in3 + [a3.Not()])
            rw.append(2 * a3)

        r_sum = model.NewIntVar(0, max_w, f"rsum_{r}")
        model.Add(r_sum == sum(rw))
        round_weights.append(r_sum)

    model.Add(sum(round_weights) <= max_w)
    for a in range(rounds):
        for b in range(a + 1, rounds + 1):
            span = b - a
            if span in known_lb and span < rounds:
                model.Add(sum(round_weights[a:b]) >= known_lb[span])

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = 2
    t0 = time.time()
    status = solver.Solve(model)
    dt = time.time() - t0
    sname = solver.StatusName(status)

    rev_w = None
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        rev_w = 0
        for r in range(rounds):
            s_in = [sum(solver.Value(S[r][l][j]) << j for j in range(64)) for l in range(8)]
            s_out = [sum(solver.Value(S[r + 1][l][j]) << j for j in range(64)) for l in range(8)]
            A_val = [0] * 8
            for k in range(4):
                tk = sum(solver.Value(t_all[r][k][j]) << j for j in range(64))
                ok, wa = xdp_add_independent(s_in[k], s_in[k + 4], tk)
                assert ok
                rev_w += wa
                A_val[k] = rol64(tk, ARX_SIGMA[k])
                A_val[k + 4] = ror64(s_in[k + 4], ARX_RHO[k]) ^ tk
            for j in range(64):
                dx5 = sum(((A_val[l] >> j) & 1) << l for l in range(5))
                dy5 = sum(((s_out[PI_V3[l]] >> j) & 1) << l for l in range(5))
                assert (dx5, dy5) in CHI5_DDT
                rev_w += CHI5_DDT[(dx5, dy5)]
                dx3 = sum(((A_val[5 + l] >> j) & 1) << l for l in range(3))
                dy3 = sum(((s_out[PI_V3[5 + l]] >> j) & 1) << l for l in range(3))
                assert (dx3, dy3) in CHI3_DDT
                rev_w += CHI3_DDT[(dx3, dy3)]
        assert rev_w <= max_w
    return sname, rev_w, dt

if __name__ == "__main__":
    known_diff = {1: 2, 2: 6}
    print("\n--- Testing P3 Diff with Pure-CNF CP-SAT ---")
    for k in [10, 11, 12, 13]:
        st, rw, dt = check_diff_cnf(3, k, known_diff, time_limit=20.0)
        print(f"P3 Diff <= {k:2d}: {st:10s} (reverified_w={rw}, {dt:.2f}s)")
        if st == "FEASIBLE" or st == "OPTIMAL":
            break
