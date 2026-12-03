import math, numpy as np
from scipy.optimize import brentq, minimize

def h_bin(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)

def phi(p, r):
    if p <= 0.0 or r <= 0.0:
        return 0.0
    return (p + r) * h_bin(p / (p + r))

# 1. Check the minimum p forced by (WR-p) + (TP) + (sum h(r_i) >= log2 m)
# Wait: for a FIXED down-set D* of size m with marginals r_1..r_n:
#   p_WR(D*) = unique p in (0, 1) such that sum_i phi(p, r_i) = log2(m)
#   p_TP(D*) = (m - 1) / (2 * m * sum_i r_i)
#   Combined bound: p >= max(p_WR(D*), p_TP(D*))!

def eval_downset_bounds(r_vec, m, name=""):
    logm = math.log2(m)
    sum_r = sum(r_vec)
    p_tp = (m - 1) / (2.0 * m * sum_r) if sum_r > 0 else 1.0
    # solve sum phi(p, r_i) = logm
    def f(p):
        return sum(phi(p, r) for r in r_vec) - logm
    if f(1e-9) >= 0:
        p_wr = 0.0
    elif f(1.0) < 0:
        p_wr = 1.0
    else:
        p_wr = brentq(f, 1e-9, 1.0)
    comb = max(p_wr, p_tp)
    if name:
        print(f"  {name:32s} (m={m:8d}, sum_r={sum_r:6.3f}): p_WR={p_wr:.6f}, p_TP={p_tp:.6f} => max={comb:.6f}")
    return p_wr, p_tp, comb

print("=== 1. Testing max(p_WR, p_TP) on structured down-sets D* ===")
# Stars of size m
for m in [10, 100, 1000, 100000]:
    eval_downset_bounds([1.0/m]*(m-1), m, f"Star m={m}")

# k disjoint d-cubes: m = k*(2^d - 1) + 1, each of k*d coords has r_i = 2^{d-1}/m
for k, d in [(2, 3), (2, 5), (2, 10), (3, 3), (5, 3), (10, 3), (10, 2), (100, 2), (1000, 2), (100, 3)]:
    m = k * ((1 << d) - 1) + 1
    r_val = (1 << (d - 1)) / m
    eval_downset_bounds([r_val]*(k*d), m, f"{k} disjoint {d}-cubes")

# Union of k-sets (down-set of all sets of size <= 2 on N elements):
for N in [5, 10, 20, 50, 200]:
    m = 1 + N + N*(N-1)//2
    # each element appears in 1 + (N-1) = N sets
    r_val = N / m
    eval_downset_bounds([r_val]*N, m, f"Hamming ball <=2 on N={N}")

# Mixture of a star (S singletons) + a d-cube (disjoint!)
print("\n=== 2. Searching Star + Cube / Star + Ball mixtures for min max(p_WR, p_TP) ===")
min_comb = 1.0
best_cfg = None
for d in range(1, 15):
    for S in [0, 1, 2, 5, 10, 20, 50, 100, 500, 2000, 10000]:
        # disjoint union of 2^d and S singletons (sharing empty set)
        m = (1 << d) + S
        r_vec = [(1 << (d-1)) / m] * d + [1.0 / m] * S
        p_wr, p_tp, comb = eval_downset_bounds(r_vec, m)
        if comb < min_comb:
            min_comb = comb
            best_cfg = (d, S, m, p_wr, p_tp, comb)
print(f"  Best Star+Cube: d={best_cfg[0]}, S={best_cfg[1]}, m={best_cfg[2]}: p_WR={best_cfg[3]:.6f}, p_TP={best_cfg[4]:.6f}, max={best_cfg[5]:.6f}")

# Union of K copies of a Hamming ball <= 2 (or <= 3), or arbitrary symmetric down-set:
# Suppose D* has a_0=1, a_1=N1 sets of size 1, a_2=N2 sets of size 2 (with N2 <= C(N1, 2)):
# Wait: what is the MINIMUM of max(p_WR, p_TP) over ALL valid down-set marginal vectors (r_1..r_n)??
# Note: in a down-set of size m with K elements of size 1 and L elements of size 2 (m = 1 + K + L):
# sum r_i = (K + 2L) / m = (m - 1 + L) / m!
# Look! If we put all L edges on a clique of size c (so L = C(c,2), K >= c):
# Wait: to make p_WR small, we want r_i SMALL (spread out!).
# To make p_TP small, we want sum r_i LARGE!
# For a fixed sum_r = S_r, to MINIMIZE sum phi(p, r_i) subject to sum r_i = S_r and 0 <= r_i <= 1/2:
# Wait: phi(p, r) = (p+r)*h(p/(p+r)) is CONCAVE in r! (Check: d^2/dr^2 = -p / (r*(p+r)*ln2) < 0!)
# Wait: CONCAVE in r means sum phi(p, r_i) is MAXIMIZED when r_i are equal, and MINIMIZED when r_i are EXTREME (as large as possible = 1/2, or 0)!!
# OH!! Wait: if sum phi(p, r_i) is MINIMIZED when r_i are LARGE, then p_WR is MAXIMIZED when r_i are LARGE,
# and p_WR is MINIMIZED when r_i are SMALL (spread out!)!!
# Let's optimize over ALL symmetric (N, m, avg_deg = sum r_i) obeying Kruskal-Katona / Han's inequality sum h(r_i) >= log2 m!!
print("\n=== 3. Global Min of max(p_WR, p_TP) under ONLY Han's inequality N*h(r) >= log2 m! ===")
# Let S = N * r = sum r_i. Then p_TP = 1 / (2*S) (as m -> inf).
# Wait: for a fixed S = N*r and fixed r -> 0 (taking N = S/r -> inf):
#   N * h(r) = S * (h(r)/r) ~ S * log2(e / r)
#   So log2(m) <= S * log2(e / r)!!
#   Meanwhile, N * phi(p, r) = S * ((p+r)/r) * h(p/(p+r))!
#   As r -> 0: ((p+r)/r) * h(p/(p+r)) ~ log2(e * p / r)!!
#   WAIT A SECOND!! CHECK THAT RATIO!!
#   N * phi(p, r) ~ S * log2(e * p / r)
#   N * h(r)      ~ S * log2(e / r)
#   IF log2(m) = N * h(r) (equality in Han's inequality, i.e. product distribution!),
#   then p_WR satisfies log2(e*p/r) = log2(e/r) => p = 1!!
#   NO! For a down-set, log2(m) is MUCH SMALLER than N*h(r) unless it's a cube!
# Let's test symmetric down-sets D* = { |C| <= k } on N elements, and general (r_1..r_n) with m = 1 + C(N,1) + ... + partial layer!
min_sym = 1.0
best_sym = None
for N in [6, 10, 15, 25, 50, 100, 300]:
    # partial layer k=2: m = 1 + N + L for L = 0..C(N,2)
    for frac in np.linspace(0.0, 1.0, 41):
        L = int(round(frac * N * (N - 1) // 2))
        m = 1 + N + L
        # average degree sum r_i = (N + 2L) / m
        r_val = (N + 2 * L) / (m * N)
        if r_val > 0.5:
            continue
        p_wr, p_tp, comb = eval_downset_bounds([r_val]*N, m)
        if comb < min_sym:
            min_sym = comb
            best_sym = (N, L, m, r_val*N, p_wr, p_tp, comb)
print(f"  Best layer-<=2 symmetric: N={best_sym[0]}, L={best_sym[1]}, m={best_sym[2]}, sum_r={best_sym[3]:.3f}: p_WR={best_sym[4]:.6f}, p_TP={best_sym[5]:.6f}, max={best_sym[6]:.6f}")

# Check exact limit as N -> inf with L = c * N^alpha (1 < alpha <= 2):
# If L = c * N^alpha (1 < alpha < 2), m ~ L, sum r_i = (N + 2L)/m -> 2!
# Wait: then p_TP -> 1/4 = 0.25!
# And r_i ~ 2/N, so N * phi(p, 2/N) ~ 2 * log2(e * p * N / 2) = 2*log2(N) + 2*log2(e*p/2)!
# Meanwhile log2(m) ~ alpha * log2(N)!
# Wait: if alpha = 2 (i.e. L = theta * N^2 / 2, fraction theta of all pairs!),
#   log2(m) = 2*log2(N) + log2(theta/2)
#   N*phi(p, 2/N) = 2*log2(N) + 2*log2(e*p/2)
#   Setting equal: 2*log2(e*p/2) = log2(theta/2) => (e*p/2)^2 = theta/2 => p = sqrt(2*theta)/e!
#   At theta = 1 (ALL pairs, full layer <= 2): p = sqrt(2)/e = 0.52026 > 0.5!!
#   WAIT A SECOND!! At theta = 0.5 (HALF of all pairs): p = 1/e = 0.3679!!
#   At theta = 0.1 (10% of all pairs): p = sqrt(0.2)/e = 0.1645!!
print("\n  OH!! Check partial layer-2 with L = theta * C(N,2) as N -> inf:")
for theta in [1.0, 0.5, 0.2, 0.1, 0.05]:
    p_lim = math.sqrt(2 * theta) / math.e
    print(f"    theta={theta:.2f}: p_WR -> {p_lim:.6f}, p_TP -> 0.250000")
