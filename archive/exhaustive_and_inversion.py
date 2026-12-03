import numpy as np
import math
import random
import time
from itertools import combinations, permutations

def compute_scores_for_order(fam_arr, ps, order):
    N = len(fam_arr)
    H_total = math.log2(N)
    codes = np.zeros(N, dtype=np.int64)
    score_num = 0.0
    cond_num = 0.0
    for b in order:
        bit = (fam_arr >> b) & 1
        K = int(codes.max()) + 1
        tot = np.bincount(codes, minlength=K)
        ones = np.bincount(codes, weights=bit, minlength=K)
        h_cond = 0.0
        hq_cond = 0.0
        for c in range(K):
            t = tot[c]
            if t <= 1:
                continue
            o = ones[c]
            if o == 0 or o == t:
                continue
            q = o / t
            hq = -q * math.log2(q) - (1.0 - q) * math.log2(1.0 - q)
            w = t / N
            h_cond += w * hq
            hq_cond += w * hq * q
        score_num += h_cond * ps[b]
        cond_num += hq_cond
        new_raw = codes * 2 + bit
        _, codes = np.unique(new_raw, return_inverse=True)
    return score_num / H_total, cond_num / H_total

def eval_family(fam_set, n, check_all_ties=False):
    arr = np.fromiter(fam_set, dtype=np.int64)
    N = len(arr)
    counts = np.array([np.count_nonzero((arr >> b) & 1) for b in range(n)], dtype=np.int64)
    ps = counts / N
    # Group by counts descending
    by_cnt = {}
    for b in range(n):
        by_cnt.setdefault(int(counts[b]), []).append(b)
    sorted_cnts = sorted(by_cnt.keys(), reverse=True)
    blocks = [by_cnt[c] for c in sorted_cnts]
    default_order = [b for bl in blocks for b in bl]
    best_s, best_c = compute_scores_for_order(arr, ps, default_order)
    if check_all_ties:
        # Check reversed and permutations if small
        rev_order = [b for bl in blocks for b in reversed(bl)]
        s2, c2 = compute_scores_for_order(arr, ps, rev_order)
        best_s = min(best_s, s2)
        best_c = min(best_c, c2)
        # If total tie permutations <= 24, check all
        prod = 1
        for bl in blocks:
            prod *= math.factorial(len(bl))
        if 1 < prod <= 24:
            from itertools import product
            for tup in product(*(permutations(bl) for bl in blocks)):
                ord_list = [b for sub in tup for b in sub]
                s2, c2 = compute_scores_for_order(arr, ps, ord_list)
                best_s = min(best_s, s2)
                best_c = min(best_c, c2)
    return best_s, best_c, ps

print("=== PART 1: Testing the X-before-Y inversion family F = A U ({1}+B) ===")
# A = 2^Y U (Y + (2^X \ {0})), B = X + 2^(Y U Z)
for a in range(1, 7):
    for b in range(1, 5):
        for c in range(0, 4):
            n = 1 + a + b + c
            if n > 13:
                continue
            # bits: Y = 0..a-1, X = a..a+b-1, Z = a+b..a+b+c-1, elem1 = a+b+c
            Y_mask = (1 << a) - 1
            X_mask = ((1 << b) - 1) << a
            bit1 = 1 << (a + b + c)
            A = set(range(1 << a))
            for xm in range(1, 1 << b):
                A.add(Y_mask | (xm << a))
            B = set()
            for ym in range(1 << a):
                for zm in range(1 << c):
                    B.add(X_mask | ym | (zm << (a + b)))
            F = A | {bit1 | s for s in B}
            s, cs, ps = eval_family(F, n, check_all_ties=True)
            if s < 0.505 or cs < 0.505:
                print(f"  a={a}, b={b}, c={c}, |F|={len(F)}: score={s:.8f}, cond={cs:.8f}, ps={np.round(ps,4)}")

print("\n=== PART 2: EXHAUSTIVE enumeration of ALL union-closed families on n=3 and n=4 ===")
def enumerate_all_uc_families(n):
    """Enumerate ALL union-closed families on [n] (both with and without empty set)."""
    # Build by iterating elements of 2^[n] in DECREASING order of popcount!
    # Wait: if we process sets in decreasing order of size, when deciding whether to include S:
    # S can be included iff for all already-included T (which have |T| >= |S| or same size), S|T is already included!
    # Actually, better: maintain a bitmask of currently included sets (since 2^4 = 16 bits!).
    # Wait: for n=4, 2^n = 16, there are 2^16 = 65536 subsets of 2^[4]!
    # Checking union closure on all 65536 subsets of 2^[4] takes < 0.2 seconds!
    M = 1 << n
    # Precompute union table
    # Use backtracking in decreasing order of mask (M-1 down to 0)!
    # Notice: if x > y, then (x | y) >= x > y, so when deciding whether to include y (going M-1 down to 0),
    # for every ALREADY chosen x > y, x | y >= x > y, so x | y has ALREADY been decided!!
    # THAT MEANS BACKTRACKING FROM M-1 DOWN TO 0 HAS ZERO FORWARD CONSTRAINTS!!
    # Every valid branch at y is simply: either don't include y, OR include y iff for all chosen x, (x | y) is in chosen!
    results = []
    chosen = []
    chosen_mask = 0 # bit x is 1 iff x in chosen

    def dfs(y, cmask):
        if y < 0:
            if len(chosen) >= 2:
                results.append(tuple(chosen))
            return
        # Branch 1: don't include y
        dfs(y - 1, cmask)
        # Branch 2: include y if compatible with all chosen
        ok = True
        for x in chosen:
            u = x | y
            if u != y and not ((cmask >> u) & 1):
                ok = False
                break
        if ok:
            chosen.append(y)
            dfs(y - 1, cmask | (1 << y))
            chosen.pop()

    dfs(M - 1, 0)
    return results

for n in [3, 4]:
    t0 = time.time()
    fams = enumerate_all_uc_families(n)
    print(f"n={n}: found {len(fams)} ALL union-closed families (size >= 2, with or without 0) in {time.time()-t0:.2f}s")
    min_s = 1.0
    min_c = 1.0
    min_s_fam = None
    min_c_fam = None
    eq_half_count = 0
    for fam in fams:
        s, c, ps = eval_family(fam, n, check_all_ties=True)
        if s < min_s - 1e-12:
            min_s = s
            min_s_fam = (fam, s, c, ps)
            print(f"  [n={n} NEW MIN SCORE] {s:.10f} (cond={c:.8f}) fam={fam} ps={np.round(ps,4)}")
        if c < min_c - 1e-12:
            min_c = c
            min_c_fam = (fam, s, c, ps)
            print(f"  [n={n} NEW MIN COND ] {c:.10f} (score={s:.8f}) fam={fam} ps={np.round(ps,4)}")
        if abs(s - 0.5) < 1e-12:
            eq_half_count += 1
    print(f"  n={n} SUMMARY: min_score={min_s:.10f}, min_cond={min_c:.10f}, exact_0.5_count={eq_half_count}")
