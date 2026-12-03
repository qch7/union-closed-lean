import numpy as np
import math
import random
from scipy.optimize import milp, LinearConstraint, Bounds

def test_subcube_packing_ilp(filter_list, n):
    """
    Given a filter F* (list of bitmasks in 0..2^n-1) of size m:
    Find choices A_F subset F (for each F in F*) such that intervals [A_F, F] are pairwise disjoint,
    MINIMIZING max_i count(i in A_F)!
    Formulate as MILP:
      Variables: x_{F, A} in {0, 1} for each F in F* and A subset F.
      Constraint 1: sum_{A subset F} x_{F, A} == 1 for each F in F*.
      Constraint 2: For each S in 2^[n], sum_{(F, A) : A subset S subset F} x_{F, A} <= 1.
      Variable t >= 0: for each bit i in 0..n-1, sum_{(F, A) : i in A} x_{F, A} <= t.
      Minimize t.
    """
    m = len(filter_list)
    pairs = [] # list of (f_idx, F, A)
    for fi, F in enumerate(filter_list):
        # iterate all submasks A of F
        A = F
        while True:
            pairs.append((fi, F, A))
            if A == 0:
                break
            A = (A - 1) & F
    num_vars = len(pairs) + 1 # last var is t
    t_idx = len(pairs)

    # Build sparse constraint matrix
    from scipy.sparse import lil_matrix
    M = 1 << n
    # Rows: m equality rows + M disjointness rows + n frequency rows
    n_rows = m + M + n
    A_mat = lil_matrix((n_rows, num_vars), dtype=float)
    lb = np.full(n_rows, -np.inf)
    ub = np.full(n_rows, np.inf)

    # 1. sum_A x_{F,A} == 1
    for fi in range(m):
        lb[fi] = 1.0
        ub[fi] = 1.0
    for idx, (fi, F, A) in enumerate(pairs):
        A_mat[fi, idx] = 1.0

    # 2. Disjointness at each S in 0..M-1
    for S in range(M):
        ub[m + S] = 1.0
    for idx, (fi, F, A) in enumerate(pairs):
        # All S with A subset S subset F: iterate submasks of (F ^ A) and OR with A
        diff = F ^ A
        sub = diff
        while True:
            S = A | sub
            A_mat[m + S, idx] = 1.0
            if sub == 0:
                break
            sub = (sub - 1) & diff

    # 3. For each bit b: sum_{i in A} x_{F,A} - t <= 0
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
    integrality[t_idx] = 0 # continuous t (or integer)
    bounds = Bounds(lb=np.zeros(num_vars), ub=np.concatenate([np.ones(len(pairs)), [float(m)]]))

    res = milp(c=c, integrality=integrality, bounds=bounds, constraints=LinearConstraint(A_mat.tocsc(), lb, ub))
    if not res.success:
        return None, None
    t_val = res.x[t_idx]
    chosen_A = [None] * m
    for idx, (fi, F, A) in enumerate(pairs):
        if res.x[idx] > 0.5:
            chosen_A[fi] = A
    return t_val / m, chosen_A

def generate_filter_from_mins(mins, n):
    M = 1 << n
    filt = []
    for x in range(M):
        for mn in mins:
            if (x & mn) == mn:
                filt.append(x)
                break
    return filt

print("=== Testing Pure Subcube-Packing Conjecture P1 (via exact MILP!) ===")
# 1. Test ALL filters on n=3 (there are 20 Dedekind numbers!)
def all_filters(n):
    M = 1 << n
    # Filter = upset. Wait: generate by backtracking from M-1 down to 0:
    # Include y iff ALL supersets y | (1<<b) (for b not in y) are already included!
    res = []
    chosen = []
    def dfs(y, cmask):
        if y < 0:
            if len(chosen) >= 2:
                res.append(tuple(chosen))
            return
        dfs(y - 1, cmask)
        # Can include y iff all y | (1<<b) are in cmask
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

for n in [3, 4]:
    filts = all_filters(n)
    print(f"\n--- n={n}: testing ALL {len(filts)} filters ---")
    min_p = 1.0
    counterexamples = 0
    for filt in filts:
        max_p, chosen_A = test_subcube_packing_ilp(filt, n)
        if max_p < min_p - 1e-9:
            min_p = max_p
            print(f"  [n={n} NEW MIN] max_p = {max_p:.6f} (m={len(filt)}), F*={filt}, A={chosen_A}")
        if max_p < 0.5 - 1e-9:
            counterexamples += 1
    print(f"n={n} SUMMARY: min max_p = {min_p:.6f}, counterexamples (<0.5) = {counterexamples}")

print("\n--- n=5: testing 40 diverse filters (hamming balls, random upsets, symmetric upsets) ---")
random.seed(42)
min_p5 = 1.0
# Include all symmetric Hamming filters {|F| >= k}
test_filts5 = []
for k in [1, 2, 3, 4]:
    test_filts5.append([x for x in range(32) if x.bit_count() >= k])
# Random filters on n=5
for _ in range(40):
    nm = random.randint(2, 6)
    mins = [random.randint(1, 31) for _ in range(nm)]
    f = generate_filter_from_mins(mins, 5)
    if 2 <= len(f) <= 28:
        test_filts5.append(f)

for idx, filt in enumerate(test_filts5):
    max_p, chosen_A = test_subcube_packing_ilp(filt, 5)
    if max_p is None:
        continue
    if max_p < min_p5 - 1e-9:
        min_p5 = max_p
        print(f"  [n=5 NEW MIN] idx={idx}, max_p = {max_p:.6f} (m={len(filt)}), A={chosen_A[:12]}")
print(f"n=5 SUMMARY: min max_p = {min_p5:.6f}")
