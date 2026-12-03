import math
import numpy as np

def h(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

def close_uc(gens):
    S = set(gens)
    while True:
        cur = list(S)
        new_elems = set()
        for i in range(len(cur)):
            a = cur[i]
            for j in range(i, len(cur)):
                u = a | cur[j]
                if u not in S:
                    new_elems.add(u)
        if not new_elems:
            break
        S |= new_elems
    return sorted(S)

def eval_uc_R(F, n, perm):
    N = len(F)
    if N <= 1: return 0.0, 1.0, 0.0
    Fp = []
    for s in F:
        ns = 0
        for k, orig in enumerate(perm):
            if (s >> orig) & 1: ns |= (1 << k)
        Fp.append(ns)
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
    return num / H, pmax, H

print("=== TEST 1B: Can REAL UC families with p_max <= 0.50 violate R = sum E[(1-X)h(X)]/H <= 0.6171? ===", flush=True)
print("  Note: 1 - c42 = 0.617115; 1 - 0.5 = 0.500000", flush=True)

rng = np.random.default_rng(2026)
for n in [4, 5, 6, 7, 8]:
    best_all = (0.0, None); best_55 = (0.0, None); best_50 = (0.0, None)
    best_min_perm_all = (0.0, None)
    for t in range(500 if n <= 6 else 250):
        k_gen = int(rng.integers(2, min(10, n + 3)))
        gens = [0]
        mode = t % 3
        for _ in range(k_gen):
            if mode == 0:
                gens.append(int(rng.integers(1, 1 << n)))
            elif mode == 1:
                bits = rng.choice(n, size=int(rng.integers(1, 3)), replace=False)
                g = 0
                for b in bits: g |= (1 << int(b))
                gens.append(g)
            else:
                # 1-bit or (n-1)-bit or random
                bits = rng.choice(n, size=int(rng.integers(1, max(2, n // 2 + 1))), replace=False)
                g = 0
                for b in bits: g |= (1 << int(b))
                gens.append(g)
        F = close_uc(gens)
        if len(F) <= 2 or len(F) > 200: continue
        ps = [sum(1 for s in F if (s >> i) & 1) / len(F) for i in range(n)]
        pm = max(ps)
        perm_asc = list(np.argsort(ps))
        perm_desc = perm_asc[::-1]
        R_asc, _, H = eval_uc_R(F, n, perm_asc)
        R_desc, _, _ = eval_uc_R(F, n, perm_desc)
        R_max = max(R_asc, R_desc)
        R_min = min(R_asc, R_desc)
        if R_max > best_all[0]: best_all = (R_max, (len(F), round(pm, 4), round(R_asc, 4), round(R_desc, 4)))
        if R_min > best_min_perm_all[0]: best_min_perm_all = (R_min, (len(F), round(pm, 4)))
        if pm <= 0.55 and R_max > best_55[0]: best_55 = (R_max, (len(F), round(pm, 4), round(R_asc, 4), round(R_desc, 4)))
        if pm <= 0.500001 and R_max > best_50[0]: best_50 = (R_max, (len(F), round(pm, 4), round(R_asc, 4), round(R_desc, 4)))
    print(f"  n={n} | max R(any)={best_all[0]:.5f} {best_all[1]} | max R(p<=0.55)={best_55[0]:.5f} {best_55[1]} | max R(p<=0.50)={best_50[0]:.5f} {best_50[1]} | max min(R_asc,R_desc)={best_min_perm_all[0]:.5f}", flush=True)
