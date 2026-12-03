import numpy as np
import random
from scipy.optimize import milp, linprog, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

# Re-run n=6 idx=25 with same seed=99 to inspect it!
random.seed(99)
for _ in range(200):
    nm = random.randint(2, 7)
    _ = [random.randint(1, 31) for _ in range(nm)]

def generate_filter_from_mins(mins, n):
    M = 1 << n
    filt = []
    for x in range(M):
        for mn in mins:
            if (x & mn) == mn:
                filt.append(x)
                break
    return filt

def solve_milp(filter_list, n):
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

def solve_lp(filter_list, n):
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
    A_eq = lil_matrix((m, num_vars), dtype=float)
    b_eq = np.ones(m)
    for idx, (fi, F, A) in enumerate(pairs):
        A_eq[fi, idx] = 1.0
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
    return res.x[t_idx] / m if res.success else None

# Reproduce n=6 filters
filts6 = [[x for x in range(64) if x.bit_count() >= k] for k in [1, 2, 3, 4, 5]]
for _ in range(60):
    nm = random.randint(2, 8)
    mins = [random.randint(1, 63) for _ in range(nm)]
    f = generate_filter_from_mins(mins, 6)
    if 2 <= len(f) <= 50:
        filts6.append(f)

filt25 = filts6[25]
val, chosen = solve_milp(filt25, 6)
print(f"n=6 idx=25: m={len(filt25)}, MILP={val:.6f} ({round(val*len(filt25))}/{len(filt25)})")
print("Pairs (A_F -> F):")
for A, F in zip(chosen, filt25):
    print(f"  {bin(A)[2:].zfill(6)} -> {bin(F)[2:].zfill(6)}")
# Check frequencies in A and in F*
cntA = [sum((a >> b) & 1 for a in chosen) for b in range(6)]
cntF = [sum((f >> b) & 1 for f in filt25) for b in range(6)]
print("Counts in A :", cntA, "sum=", sum(cntA), "avg|A|=", sum(cntA)/len(filt25), "0.5*log2(m)=", 0.5*np.log2(len(filt25)))
print("Counts in F*:", cntF)
# Check if A is union-closed!
Aset = set(chosen)
uc = all((a | b) in Aset for a in chosen for b in chosen)
print("Is A union-closed?", uc)

# Now test: what about taking a DIRECT PRODUCT of filt25 with itself? No, product preserves max_p = 7/15!
# What about searching for EVEN LOWER LP/MILP on n=6, 7?
print("\n=== Searching for lowest LP on n=6 (200 random filters) and n=7 (50 sparse filters) ===")
min_lp6 = 1.0
for _ in range(200):
    nm = random.randint(2, 10)
    mins = [random.randint(7, 63) for _ in range(nm)]
    f = generate_filter_from_mins(mins, 6)
    if 3 <= len(f) <= 35:
        v = solve_lp(f, 6)
        if v is not None and v < min_lp6 - 1e-6:
            min_lp6 = v
            iv, ch = solve_milp(f, 6)
            print(f"  [n=6] m={len(f):2d}, LP={v:.6f}, MILP={iv:.6f} ({round(iv*len(f))}/{len(f)})")

min_lp7 = 1.0
for _ in range(40):
    nm = random.randint(3, 12)
    mins = [random.randint(15, 127) for _ in range(nm)]
    f = generate_filter_from_mins(mins, 7)
    if 4 <= len(f) <= 30:
        v = solve_lp(f, 7)
        if v is not None and v < min_lp7 - 1e-6:
            min_lp7 = v
            print(f"  [n=7] m={len(f):2d}, LP={v:.6f}")
