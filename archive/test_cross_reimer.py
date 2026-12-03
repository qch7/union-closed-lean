import math, random, numpy as np

def sub_H_fast(elems, mask):
    counts = {}
    for e in elems:
        p = e & mask
        counts[p] = counts.get(p, 0) + 1
    N = len(elems)
    return -sum((c / N) * math.log2(c / N) for c in counts.values())

def chain_H(elems, order):
    m = 0; prev = 0.0; out = []
    for b in order:
        m |= (1 << b)
        cur = sub_H_fast(elems, m)
        out.append(cur - prev)
        prev = cur
    return out

def close_uc(gens, cap=1500):
    s = set(gens); lst = list(s); idx = 0
    while idx < len(lst):
        a = lst[idx]
        for j in range(idx + 1):
            u = a | lst[j]
            if u not in s:
                s.add(u); lst.append(u)
                if len(lst) > cap: return None
        idx += 1
    return tuple(lst)

# 1. Test worst-order p_H on {00, 01, 11} and general families:
# Wait: what about {empty} U ({1} x {0,1}^K) in INCREASING order (low-p bits FIRST, high-p bit LAST!)?
for K in [1, 2, 3, 5, 8, 12]:
    fam = [0] + [(1 << K) | x for x in range(1 << K)]
    N = len(fam); H = math.log2(N)
    # Increasing order: bits 0..K-1 first (p = 2^{K-1}/(2^K+1)), then bit K last (p = 2^K/(2^K+1))!
    hs = chain_H(fam, list(range(K + 1)))
    ps = [sum(1 for e in fam if (e >> b) & 1) / N for b in range(K + 1)]
    val_inc = sum(hs[i] * ps[i] for i in range(K + 1)) / H
    print(f"[empty U 1xCube K={K:2d} INC order] pH_inc = {val_inc:.6f}")

# 2. Test {0^n, 0^{n-1}1, ..., 1^n} (the chain of size n+1!) in INCREASING order!
for n in [2, 5, 10, 20, 50]:
    fam = [(1 << k) - 1 for k in range(n + 1)] # bit 0 is highest p = n/(n+1), bit n-1 is lowest p = 1/(n+1)
    N = len(fam); H = math.log2(N)
    # Increasing p order: bit n-1, n-2, ..., 0
    order_inc = list(range(n - 1, -1, -1))
    hs = chain_H(fam, order_inc)
    ps = [sum(1 for e in fam if (e >> b) & 1) / N for b in order_inc]
    val_inc = sum(hs[i] * ps[i] for i in range(n)) / H
    order_dec = list(range(n))
    hs_d = chain_H(fam, order_dec)
    ps_d = [sum(1 for e in fam if (e >> b) & 1) / N for b in order_dec]
    val_dec = sum(hs_d[i] * ps_d[i] for i in range(n)) / H
    print(f"[CHAIN n={n:2d}] pH_inc = {val_inc:.6f} | pH_dec = {val_dec:.6f}")

# 3. Test Cross-Reimer ratio = sum_{k} (H_k^0 p_k^1 + H_k^1 p_k^0) / H(F_0)
#    across 3000 genuine UC splits F = ({0} x F_0) U ({1} x F_1) on n=4,5,6,7!
rng = random.Random(42)
min_cr_dec = 9.0; wit_dec = None
min_cr_inc = 9.0; wit_inc = None
min_cr_best = 9.0
# Also check exact 4-term decomposition on n=4,5,6,7!
min_t14 = 9.0; min_t2 = 9.0; min_t3 = 9.0
for n in [4, 5, 6, 7]:
    for _ in range(1000):
        gens = [0] + rng.sample(range(1, 1 << n), rng.choice([3, 4, 5, 6]))
        f = close_uc(gens, cap=400)
        if f is None or len(f) < 3: continue
        N = len(f)
        ps = [sum(1 for e in f if (e >> b) & 1) / N for b in range(n)]
        order = sorted(range(n), key=lambda b: -ps[b])
        b0 = order[0]
        F0 = [e for e in f if not ((e >> b0) & 1)]
        F1 = [e for e in f if ((e >> b0) & 1)]
        if len(F0) < 2 or len(F1) < 2: continue
        rest_dec = order[1:]
        rest_inc = list(reversed(rest_dec))
        H0 = math.log2(len(F0)); H1 = math.log2(len(F1))
        p0_d = [sum(1 for e in F0 if (e >> b) & 1) / len(F0) for b in rest_dec]
        p1_d = [sum(1 for e in F1 if (e >> b) & 1) / len(F1) for b in rest_dec]
        h0_d = chain_H(F0, rest_dec)
        h1_d = chain_H(F1, rest_dec)
        cr_dec = sum(h0_d[i]*p1_d[i] + h1_d[i]*p0_d[i] for i in range(n - 1)) / H0
        if cr_dec < min_cr_dec:
            min_cr_dec = cr_dec; wit_dec = (n, len(F0), len(F1), cr_dec, ps[b0], p0_d[:5], p1_d[:5])
        # Check terms 2 and 3 in the order rest_dec!
        ex0 = sum(h0_d[i]*(p0_d[i] - 0.5) for i in range(n - 1)) / H0
        ex1 = sum(h1_d[i]*(p1_d[i] - 0.5) for i in range(n - 1)) / H1
        if ex0 < min_t2: min_t2 = ex0
        if ex1 < min_t3: min_t3 = ex1
        # Check inc order too
        p0_i = list(reversed(p0_d)); p1_i = list(reversed(p1_d))
        h0_i = chain_H(F0, rest_inc); h1_i = chain_H(F1, rest_inc)
        cr_inc = sum(h0_i[i]*p1_i[i] + h1_i[i]*p0_i[i] for i in range(n - 1)) / H0
        if cr_inc < min_cr_inc:
            min_cr_inc = cr_inc; wit_inc = (n, len(F0), len(F1), cr_inc, ps[b0])

print(f"\n[CROSS-REIMER over 4000 UC splits (n=4..7)]")
print(f"  MIN CR (dec-p(F) order) = {min_cr_dec:.6f} | wit={wit_dec}")
print(f"  MIN CR (inc-p(F) order) = {min_cr_inc:.6f} | wit={wit_inc}")
print(f"  MIN Excess(F0)/H0 in dec-p(F) order = {min_t2:.6f}")
print(f"  MIN Excess(F1)/H1 in dec-p(F) order = {min_t3:.6f}")
