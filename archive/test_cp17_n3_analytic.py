import math
import itertools

def h(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

def D(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return x * (1.0 - x) * math.log2((1.0 - x) / x)

def compute_deltas(F, n):
    # Compute Delta_k for k = 0..n-1 under perm (0, 1, ..., n-1)
    # Using exact Theorem 34 formula:
    # Delta_k = E[D(X_k)] + 2 * sum_{i=k+1}^{n-1} E_a[ X_k(a)*(1-X_k(a)) * E_{b0 in F_{a0}, b1 in F_{a1}} ( h(max(X_i(b0), X_i(b1))) - (h(X_i(b0))+h(X_i(b1)))/2 ) ]
    # Wait: verify exact coupling in Theorem 34!
    # In Theorem 34, given prefix a (length k), A_k=0, B_k=1, and AFTER step k we run INDEPENDENT (theta=0) or COMONOTONIC?
    # Check: Theorem 34 is the derivative at theta=0 of mix(theta)? No! Check the exact formula from summary:
    # Delta_k = E[D(X_k)] + 2 * sum_{i>k} E[ X_k(1-X_k) * (h(max(X_i^(k), Y_i^(k))) - (h(X_i^(k))+h(Y_i^(k)))/2) ]
    # where (X_i^(k), Y_i^(k)) are coupled COMONOTONICALLY after k (i.e. derivative at theta=1 of mix(theta)!)!
    # Let's compute BOTH independent-after-k and comonotonic-after-k!
    N = len(F)
    # Build prefix trees
    # For prefix of length L, map prefix_bits -> list of full sets
    by_pref = [{} for _ in range(n + 1)]
    for s in F:
        for L in range(n + 1):
            pref = s & ((1 << L) - 1) # use bit 0 as first coord!
            by_pref[L].setdefault(pref, []).append(s)

    def x_cond(pref, L):
        lst = by_pref[L].get(pref, [])
        if not lst: return 0.0
        cnt = sum(1 for s in lst if (s >> L) & 1)
        return cnt / len(lst)

    # For comonotonic coupling starting from (pref0, pref1) at depth L:
    # Given current (a, b) at depth j (j >= k+1):
    # x = x_cond(a, j), y = x_cond(b, j)
    # comonotonic transitions:
    #   (0,0): 1 - max(x, y)
    #   (1,1): min(x, y)
    #   (1,0): max(0, x - y)
    #   (0,1): max(0, y - x)
    deltas_como = []
    for k in range(n):
        dk = 0.0
        for pref, lst in by_pref[k].items():
            w = len(lst) / N
            xk = x_cond(pref, k)
            if xk <= 0.0 or xk >= 1.0:
                continue
            dk += w * D(xk)
            # Propagate comonotonic distribution starting from (a0, a1) at depth k+1
            p0 = pref
            p1 = pref | (1 << k)
            dist = {(p0, p1): 1.0}
            for i in range(k + 1, n):
                contrib = 0.0
                ndist = {}
                for (a, b), prob in dist.items():
                    xi = x_cond(a, i)
                    yi = x_cond(b, i)
                    contrib += prob * (h(max(xi, yi)) - 0.5 * (h(xi) + h(yi)))
                    # Transition to depth i+1
                    p00 = 1.0 - max(xi, yi)
                    p11 = min(xi, yi)
                    p10 = max(0.0, xi - yi)
                    p01 = max(0.0, yi - xi)
                    bit = 1 << i
                    if p00 > 0: ndist[(a, b)] = ndist.get((a, b), 0.0) + prob * p00
                    if p11 > 0: ndist[(a | bit, b | bit)] = ndist.get((a | bit, b | bit), 0.0) + prob * p11
                    if p10 > 0: ndist[(a | bit, b)] = ndist.get((a | bit, b), 0.0) + prob * p10
                    if p01 > 0: ndist[(a, b | bit)] = ndist.get((a, b | bit), 0.0) + prob * p01
                dk += w * 2.0 * xk * (1.0 - xk) * contrib
                dist = ndist
        deltas_como.append(dk)
    return deltas_como

# Exhaustive check on ALL n=3 subsets with p_max < 0.5!
n = 3
low_p = []
survivors = []
min_max_delta = 1e9
closest = None
for mask in range(1, 1 << (1 << n)):
    F = [s for s in range(1 << n) if (mask >> s) & 1]
    if len(F) < 2: continue
    ps = [sum(1 for s in F if (s >> i) & 1) / len(F) for i in range(n)]
    pmax = max(ps)
    if pmax < 0.5 - 1e-12:
        low_p.append((F, ps))
        ds = compute_deltas(F, n)
        md = max(ds)
        if md <= 1e-12:
            survivors.append((F, ps, ds))
        if md < min_max_delta:
            min_max_delta = md
            closest = (F, ps, ds)

print(f"n=3 total subsets with p_max < 0.5: {len(low_p)}")
print(f"n=3 survivors of Delta_k <= 0:      {len(survivors)}")
print(f"Closest n=3 subset (min max_k Delta_k):")
F, ps, ds = closest
print(f"  F = {[format(s, '03b')[::-1] for s in F]} (|F|={len(F)})")
print(f"  ps = {[round(p, 4) for p in ps]}")
print(f"  Delta = {[round(d, 6) for d in ds]}")

# Check sum_k Delta_k for ALL n=3 subsets with p_max < 0.5!
min_sum = 1e9
min_sum_F = None
neg_sum_cnt = 0
for F, ps in low_p:
    ds = compute_deltas(F, n)
    sd = sum(ds)
    if sd <= 1e-12:
        neg_sum_cnt += 1
    if sd < min_sum:
        min_sum = sd
        min_sum_F = (F, ps, ds)
print(f"\nWAIT: Check SUM_k Delta_k on ALL {len(low_p)} n=3 subsets with p_max < 0.5:")
print(f"  Count with sum(Delta_k) <= 0: {neg_sum_cnt}")
print(f"  Min sum(Delta_k) = {min_sum:+.6f} on F={[format(s,'03b')[::-1] for s in min_sum_F[0]]}, ps={[round(p,4) for p in min_sum_F[1]]}, ds={[round(d,6) for d in min_sum_F[2]]}")
