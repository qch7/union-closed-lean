import numpy as np
import random
from scipy.optimize import milp, linprog, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

def solve_subcube_packing(filter_list, n, integer=False):
    m = len(filter_list)
    pairs = []
    for fi, F in enumerate(filter_list):
        A = F
        while True:
            pairs.append((fi, F, A))
            if A == 0:
                break
            A = (A - 1) & F
    num_vars = len(pairs) + 1
    t_idx = len(pairs)
    M = 1 << n

    if not integer:
        # Use scipy linprog (HiGHS) to also get duals!
        # Equality: sum_A x_{F,A} = 1 (m rows)
        A_eq = lil_matrix((m, num_vars), dtype=float)
        b_eq = np.ones(m)
        for idx, (fi, F, A) in enumerate(pairs):
            A_eq[fi, idx] = 1.0

        # Inequality: M disjointness + n frequency
        A_ub = lil_matrix((M + n, num_vars), dtype=float)
        b_ub = np.zeros(M + n)
        b_ub[:M] = 1.0
        for idx, (fi, F, A) in enumerate(pairs):
            diff = F ^ A
            sub = diff
            while True:
                S = A | sub
                A_ub[S, idx] = 1.0
                if sub == 0:
                    break
                sub = (sub - 1) & diff
        for b in range(n):
            A_ub[M + b, t_idx] = -1.0
            bit = 1 << b
            for idx, (fi, F, A) in enumerate(pairs):
                if A & bit:
                    A_ub[M + b, idx] = 1.0

        c = np.zeros(num_vars)
        c[t_idx] = 1.0
        res = linprog(c, A_ub=A_ub.tocsc(), b_ub=b_ub, A_eq=A_eq.tocsc(), b_eq=b_eq, bounds=(0, None), method="highs")
        if not res.success:
            return None, None
        return res.x[t_idx] / m, res
    else:
        n_rows = m + M + n
        A_mat = lil_matrix((n_rows, num_vars), dtype=float)
        lb = np.full(n_rows, -np.inf)
        ub = np.full(n_rows, np.inf)
        for fi in range(m):
            lb[fi] = 1.0
            ub[fi] = 1.0
        for idx, (fi, F, A) in enumerate(pairs):
            A_mat[fi, idx] = 1.0
            diff = F ^ A
            sub = diff
            while True:
                S = A | sub
                A_mat[m + S, idx] = 1.0
                if sub == 0:
                    break
                sub = (sub - 1) & diff
        for S in range(M):
            ub[m + S] = 1.0
        for b in range(n):
            ub[m + M + b] = 0.0
            A_mat[m + M + b, t_idx] = -1.0
            bit = 1 << b
            for idx, (fi, F, A) in enumerate(pairs):
                if A & bit:
                    A_mat[m + M + b, idx] = 1.0
        c = np.zeros(num_vars)
        c[t_idx] = 1.0
        integrality = np.ones(num_vars, dtype=int)
        integrality[t_idx] = 0
        bounds = Bounds(lb=np.zeros(num_vars), ub=np.concatenate([np.ones(len(pairs)), [float(m)]]))
        res = milp(c=c, integrality=integrality, bounds=bounds, constraints=LinearConstraint(A_mat.tocsc(), lb, ub))
        if not res.success:
            return None, None
        chosen_A = [None] * m
        for idx, (fi, F, A) in enumerate(pairs):
            if res.x[idx] > 0.5:
                chosen_A[fi] = A
        return res.x[t_idx] / m, chosen_A

def all_filters(n):
    M = 1 << n
    res = []
    chosen = []
    def dfs(y, cmask):
        if y < 0:
            if len(chosen) >= 2:
                res.append(tuple(chosen))
            return
        dfs(y - 1, cmask)
        ok = True
        for b in range(n):
            if not ((y >> b) & 1):
                if not ((cmask >> (y | (1 << b))) & 1):
                    ok = False
                    break
        if ok:
            chosen.append(y)
            dfs(y - 1, cmask | (1 << y))
            chosen.pop()
    dfs(M - 1, 0)
    return res

def generate_filter_from_mins(mins, n):
    M = 1 << n
    filt = []
    for x in range(M):
        for mn in mins:
            if (x & mn) == mn:
                filt.append(x)
                break
    return filt

print("=== 1. LP RELAXATION on ALL filters for n=3 (18) and n=4 (166) ===")
for n in [3, 4]:
    filts = all_filters(n)
    min_lp = 1.0
    worst = None
    for filt in filts:
        val, res = solve_subcube_packing(filt, n, integer=False)
        if val < min_lp - 1e-9:
            min_lp = val
            worst = (filt, val)
    print(f"  n={n}: min LP opt = {min_lp:.8f}, worst F* = {worst[0]}")

print("\n=== 2. LP RELAXATION on n=5 (200 random + ALL symmetric filters) ===")
random.seed(99)
min_lp5 = 1.0
worst5 = None
filts5 = [[x for x in range(32) if x.bit_count() >= k] for k in [1, 2, 3, 4]]
for _ in range(200):
    nm = random.randint(2, 7)
    mins = [random.randint(1, 31) for _ in range(nm)]
    f = generate_filter_from_mins(mins, 5)
    if 2 <= len(f) <= 31:
        filts5.append(f)
for idx, filt in enumerate(filts5):
    val, res = solve_subcube_packing(filt, 5, integer=False)
    if val < min_lp5 - 1e-9:
        min_lp5 = val
        worst5 = (idx, filt, val)
        print(f"  [n=5 NEW MIN LP] idx={idx}, m={len(filt)}, LP={val:.8f}")
print(f"  n=5 min LP opt = {min_lp5:.8f}")

print("\n=== 3. LP RELAXATION & MILP on n=6 (symmetric + random filters) ===")
min_lp6 = 1.0
filts6 = [[x for x in range(64) if x.bit_count() >= k] for k in [1, 2, 3, 4, 5]]
# Also add asymmetric filters: e.g. F* generated by 2-sets, 3-sets, 4-sets
for _ in range(60):
    nm = random.randint(2, 8)
    mins = [random.randint(1, 63) for _ in range(nm)]
    f = generate_filter_from_mins(mins, 6)
    if 2 <= len(f) <= 50:
        filts6.append(f)
for idx, filt in enumerate(filts6):
    val, res = solve_subcube_packing(filt, 6, integer=False)
    if val < min_lp6 - 1e-9:
        min_lp6 = val
        print(f"  [n=6 NEW MIN LP] idx={idx}, m={len(filt)}, LP={val:.8f}")
        if val < 0.5 - 1e-7:
            # Check MILP too!
            ival, chosen = solve_subcube_packing(filt, 6, integer=True)
            print(f"    -> MILP on same filter = {ival:.8f}, chosen={chosen[:12]}")
print(f"  n=6 min LP opt = {min_lp6:.8f}")

print("\n=== 4. Symmetric filters on n=7 (|F| >= k) LP relaxation ===")
for k in [3, 4, 5, 6]:
    filt = [x for x in range(128) if x.bit_count() >= k]
    val, res = solve_subcube_packing(filt, 7, integer=False)
    print(f"  n=7, |F|>={k} (m={len(filt)}): LP = {val:.8f}")
    if val < 0.5 - 1e-7:
        ival, chosen = solve_subcube_packing(filt, 7, integer=True)
        print(f"    -> MILP = {ival:.8f}")
