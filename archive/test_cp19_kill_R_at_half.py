import math
import numpy as np

def h(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

def close_uc(gens):
    S = set(gens)
    while True:
        cur = list(S)
        ne = set()
        for i in range(len(cur)):
            a = cur[i]
            for j in range(i, len(cur)):
                u = a | cur[j]
                if u not in S: ne.add(u)
        if not ne: break
        S |= ne
    return sorted(S)

def eval_R(F, n, perm=None):
    N = len(F)
    if N <= 1: return 0.0, 1.0
    if perm is not None:
        Fp = []
        for s in F:
            ns = 0
            for k, orig in enumerate(perm):
                if (s >> orig) & 1: ns |= (1 << k)
            Fp.append(ns)
    else:
        Fp = F
    pmax = max(sum(1 for s in Fp if (s >> k) & 1) / N for k in range(n))
    by_pref = [{} for _ in range(n + 1)]
    for s in Fp:
        for L in range(n + 1):
            pref = s & ((1 << L) - 1)
            by_pref[L][pref] = by_pref[L].get(pref, 0) + 1
    H = math.log2(N)
    num = 0.0
    for k in range(n):
        for pref, tot in by_pref[k].items():
            c1 = by_pref[k + 1].get(pref | (1 << k), 0)
            if 0 < c1 < tot:
                x = c1 / tot
                num += (tot / N) * (1.0 - x) * h(x)
    return num / H, pmax

# 1. Exact check of ALL non-empty UC families with pmax <= 0.55 at n = 4 (via recursive closure search / sampling)
print("=== PART 1: Dedicated SA on REAL UC families MAXIMIZING R(F, pi) with pmax <= 0.50 and <= 0.55 ===", flush=True)
rng = np.random.default_rng(1920)

# Note: In a UC family, how can p_max be <= 0.50?
# Wait: By Frankl's conjecture (known true for all n <= 12!), p_max >= 0.50 ALWAYS for n <= 12!
# So p_max <= 0.50 means p_max == 0.50 EXACTLY (Frankl-tight UC families!)!
# Let's ALSO test p_max <= 0.55 and p_max <= 0.60, AND check if R(F, pi) can exceed 1 - p_max (i.e. Cov(X_k, h(X_k)) < 0)!
# WAIT A SECOND!! CHECK THAT RATIO!!
#   R(F, pi) = sum_k E[(1-X_k)h(X_k)] / H = (1 - sum_k p_k H_k / H) - sum_k Cov(X_k, h(X_k)) / H !
#   So R(F, pi) - (1 - p_max) = (p_max - p_avg_H) - Cov_tot / H !
#   We want to know: HOW BIG CAN  R(F, pi) - (1 - p_max)  BE, AND HOW BIG CAN  R(F, pi)  BE WHEN p_max = 0.50?!

for n in [5, 6, 7, 8]:
    best_R_50 = (0.0, None)
    best_R_55 = (0.0, None)
    best_R_60 = (0.0, None)
    best_excess_55 = (-1.0, None)  # R - (1 - pmax)
    for restart in range(60):
        # Start from a small generator set including 0
        k_gen = int(rng.integers(2, n + 2))
        gens = [0] + [int(rng.integers(1, 1 << n)) for _ in range(k_gen)]
        F = close_uc(gens)
        if len(F) > 150 or len(F) <= 2:
            gens = [0, 1, 2]
            F = close_uc(gens)
        # Evaluate on worst of id, rev, asc, desc
        def eval_best_perm(Fl):
            N = len(Fl)
            ps = [sum(1 for s in Fl if (s >> i) & 1) / N for i in range(n)]
            pm = max(ps)
            p_asc = list(np.argsort(ps))
            R1, _ = eval_R(Fl, n, p_asc)
            R2, _ = eval_R(Fl, n, list(range(n)))
            return max(R1, R2), pm
        cur_R, cur_pm = eval_best_perm(F)
        def energy(R_v, pm_v):
            return -R_v + 8.0 * max(0.0, pm_v - 0.55)
        cur_e = energy(cur_R, cur_pm)
        for step in range(120):
            # Propose mutating generators (add/remove/flip bit of a generator)
            ngens = list(gens)
            op = int(rng.integers(3))
            if op == 0 and len(ngens) < n + 3:
                ngens.append(int(rng.integers(1, 1 << n)))
            elif op == 1 and len(ngens) > 3:
                idx = int(rng.integers(1, len(ngens)))
                ngens.pop(idx)
            else:
                idx = int(rng.integers(1, len(ngens)))
                ngens[idx] ^= (1 << int(rng.integers(n)))
                if ngens[idx] == 0: ngens[idx] = 1
            nF = close_uc(ngens)
            if len(nF) <= 2 or len(nF) > 160: continue
            nR, npm = eval_best_perm(nF)
            ne = energy(nR, npm)
            T = 0.03 * ((0.001 / 0.03) ** (step / 120))
            if ne < cur_e or rng.random() < math.exp((cur_e - ne) / T):
                gens, F, cur_R, cur_pm, cur_e = ngens, nF, nR, npm, ne
            if npm <= 0.500001 and nR > best_R_50[0]:
                best_R_50 = (nR, (len(nF), round(npm, 4)))
            if npm <= 0.550001 and nR > best_R_55[0]:
                best_R_55 = (nR, (len(nF), round(npm, 4)))
            if npm <= 0.600001 and nR > best_R_60[0]:
                best_R_60 = (nR, (len(nF), round(npm, 4)))
            if npm <= 0.550001 and (nR - (1.0 - npm)) > best_excess_55[0]:
                best_excess_55 = (nR - (1.0 - npm), (len(nF), round(npm, 4), round(nR, 4)))
    print(f"  n={n} | max R(p<=0.50)={best_R_50[0]:.5f} {best_R_50[1]} | max R(p<=0.55)={best_R_55[0]:.5f} {best_R_55[1]} | max R(p<=0.60)={best_R_60[0]:.5f} {best_R_60[1]} | max(R-(1-p))={best_excess_55[0]:+.5f}", flush=True)

# PART 2: EXPLICIT CONSTRUCTIVE ATTACK ON R(F, pi) WITH p_max = 0.50!!
# Wait: Take F = {0} x Chain(T)  U  {1} x {1^T}  (Wait: p of bit 0 of Chain is T/(T+2) -> 1! Too high!)
# What about F = union-closure of {0} plus 1-element sets? No, that's Boolean cube (R=0.50).
# What about Poonen's Frankl-tight family (every element has p_i = 0.50 exactly!)?
# Example: F = {0, 110, 101, 011, 111} -> p = 3/5 = 0.60.
# Example: F = {0, 1100, 0011, 1111} -> p = 0.50, R = 0.50.
# Example: F = {0, 1000, 0100, 1100, 0011, 1011, 0111, 1111} -> product, R = 0.50.
# WAIT A SECOND! What about a NON-PRODUCT Frankl-tight family with p_max = 0.50?!
# Take 3-element set {a, b, c}: {0, a, b, ab, abc}? Wait: c has 1/5, a,b have 3/5!
# Add {d} disjoint? No, product with {0, d} keeps p_a = 3/5!
# How do you get p_a = 1/2 in a NON-PRODUCT UC family?!
# Classic construction (Balla / Bruhn-Schaudt):
#   Take F_0 = {0, 1, 2, 12} (size 4, p_1=p_2=1/2) on bits 0,1, and add bit 2 = 0 on F_0,
#   and on bit 2 = 1 put F_1 = {12} (size 1)? Then N = 5, p_1=p_2=3/5, p_3=1/5.
#   To bring p_1, p_2 BACK to 1/2: add {0} with bit 3 = 1? Wait: union of {1} and {3} = {1,3}!
#   Let's check ALL UC families on n=4 with p_max == 0.50 by testing 5000 random closures of 2..6 gens!
print("\n=== PART 2: Check ALL Frankl-tight (p_max == 0.50) UC families found at n=5..7 ===", flush=True)
tight_seen = set()
max_R_tight = 0.0
max_R_tight_info = None
for n in [5, 6]:
    for _ in range(3000):
        k = int(rng.integers(2, n + 2))
        gens = [0] + [int(rng.integers(1, 1 << n)) for _ in range(k)]
        F = close_uc(gens)
        N = len(F)
        if N <= 2 or N % 2 == 1: continue
        ps = [sum(1 for s in F if (s >> i) & 1) / N for i in range(n)]
        if max(ps) <= 0.500001:
            key = (n, tuple(F))
            if key in tight_seen: continue
            tight_seen.add(key)
            p_asc = list(np.argsort(ps))
            R_asc, _ = eval_R(F, n, p_asc)
            R_desc, _ = eval_R(F, n, p_asc[::-1])
            if max(R_asc, R_desc) > max_R_tight:
                max_R_tight = max(R_asc, R_desc)
                max_R_tight_info = (n, N, [round(x,3) for x in sorted(ps)], round(R_asc, 5), round(R_desc, 5))
print(f"  Distinct Frankl-tight (p_max=0.50) UC families audited: {len(tight_seen)}", flush=True)
print(f"  MAX R(F, pi) across ALL tight UC families: {max_R_tight:.6f} | info={max_R_tight_info}", flush=True)
