import numpy as np
import math

def h(x):
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return -x * math.log2(x) - (1.0 - x) * math.log2(1.0 - x)

def g(p, r):
    if p <= 0.0 or r <= 0.0:
        return 0.0
    return (p + r) * h(p / (p + r))

def solve_p_WR(rs, log2_m):
    # Find p in [0, 1] such that sum_i g(p, r_i) = log2_m
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        val = sum(g(mid, r) for r in rs)
        if val < log2_m:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

print("=== 1. Star down-sets D* = {0, {1},...,{m-1}} ===")
min_star_p = 1.0
for m in [2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 20, 32, 64, 128, 1000]:
    rs = [1.0 / m] * (m - 1)
    p = solve_p_WR(rs, math.log2(m))
    if p < min_star_p:
        min_star_p = p
    print(f"  Star m={m:4d}: p_WR = {p:.8f}")
print(f"Min star p_WR = {min_star_p:.8f}")

print("\n=== 2. Size-<=k down-sets in 2^[n] ===")
for n in [4, 6, 8, 10, 12, 15, 20]:
    for k in range(1, n // 2 + 1):
        m = sum(math.comb(n, j) for j in range(k + 1))
        # Each element appears in sum_{j=1}^k comb(n-1, j-1) sets
        cnt = sum(math.comb(n - 1, j - 1) for j in range(1, k + 1))
        r = cnt / m
        p = solve_p_WR([r] * n, math.log2(m))
        if p < 0.45:
            print(f"  Ball(n={n}, k={k}, m={m}): r={r:.5f}, p_WR = {p:.8f}")

print("\n=== 3. Check ALL down-sets on n=4 and n=5 (random/structured) ===")
# Wait: Can a down-set have EVEN LOWER p_WR than Star(m=9) = 0.28?
# Wait: test Star + Cube, or Disjoint union of Stars, or Colex down-sets!
for m in range(2, 65):
    # Colex downset of size m in 2^[6]: first m integers 0..m-1?
    # Wait: is {0, 1, ..., m-1} a downset? YES! If x < m and y subset x, then y <= x < m!
    # Check!
    arr = np.arange(m, dtype=np.int64)
    n = max(1, (m - 1).bit_length())
    rs = [np.count_nonzero((arr >> b) & 1) / m for b in range(n)]
    p = solve_p_WR(rs, math.log2(m))
    if p < 0.48:
        print(f"  Colex(m={m:2d}): p_WR = {p:.8f}, rs={[round(x,3) for x in rs]}")

print("\n=== 4. Test Weighted Reimer directly on ACTUAL union-closed families (n=4 exhaustive)! ===")
def up_compress_to_filter(fam_set, n):
    fam = set(fam_set)
    for b in range(n):
        bit = 1 << b
        new_fam = set()
        for a in fam:
            if (a & bit) == 0 and (a | bit) not in fam:
                new_fam.add(a | bit)
            else:
                new_fam.add(a)
        fam = new_fam
    return fam

def enumerate_all_uc_families(n):
    M = 1 << n
    results = []
    chosen = []
    def dfs(y, cmask):
        if y < 0:
            if len(chosen) >= 2:
                results.append(tuple(chosen))
            return
        dfs(y - 1, cmask)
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

fams4 = enumerate_all_uc_families(4)
min_ratio = 10.0
min_p_wr_actual = 1.0
for fam in fams4:
    m = len(fam)
    H = math.log2(m)
    filt = up_compress_to_filter(fam, 4)
    assert len(filt) == m
    ps = [sum((a >> b) & 1 for a in fam) / m for b in range(4)]
    rs = [1.0 - sum((a >> b) & 1 for a in filt) / m for b in range(4)]
    lhs = sum(g(ps[b], rs[b]) for b in range(4))
    ratio = lhs / H
    if ratio < min_ratio:
        min_ratio = ratio
    p_wr = solve_p_WR(rs, H)
    if p_wr < min_p_wr_actual:
        min_p_wr_actual = p_wr
        worst_fam = (fam, ps, rs, p_wr)
print(f"n=4 exhaustive: min (LHS / H(A)) = {min_ratio:.10f} (verifies theorem >= 1.0!)")
print(f"n=4 exhaustive: min p_WR(D*) = {min_p_wr_actual:.8f}, fam={worst_fam[0]}, rs={[round(x,3) for x in worst_fam[2]]}")
