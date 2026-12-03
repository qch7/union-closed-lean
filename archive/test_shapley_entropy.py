import math, random, itertools, numpy as np

def h(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return -x * math.log2(x) - (1.0 - x) * math.log2(1.0 - x)

def sub_H(elems, subset_mask):
    # Entropy of projection of uniform(elems) onto bits in subset_mask
    counts = {}
    for e in elems:
        proj = e & subset_mask
        counts[proj] = counts.get(proj, 0) + 1
    N = len(elems)
    return -sum((c / N) * math.log2(c / N) for c in counts.values())

def shapley_entropy_avg_p(elems, d):
    # Exact Shapley value w_i = E_pi [ H(S U {i}) - H(S) ] where S is uniform over sizes 0..d-1
    H_sub = [sub_H(elems, m) for m in range(1 << d)]
    H_tot = H_sub[(1 << d) - 1]
    if H_tot < 1e-12: return 1.0, 1.0, 1.0
    ps = [sum(1 for e in elems if (e >> b) & 1) / len(elems) for b in range(d)]
    # Shapley weights:
    fact = [math.factorial(k) for k in range(d + 1)]
    w_shap = [0.0] * d
    for m in range(1 << d):
        sz = bin(m).count("1")
        for b in range(d):
            if not ((m >> b) & 1):
                coeff = fact[sz] * fact[d - 1 - sz] / fact[d]
                w_shap[b] += coeff * (H_sub[m | (1 << b)] - H_sub[m])
    avg_shap = sum(w_shap[b] * ps[b] for b in range(d)) / H_tot
    # Also min and max over all d! orders (if d <= 5)
    min_ord = 2.0; max_ord = 0.0
    for perm in itertools.permutations(range(d)):
        m = 0; num = 0.0
        for b in perm:
            dh = H_sub[m | (1 << b)] - H_sub[m]
            num += dh * ps[b]
            m |= (1 << b)
        val = num / H_tot
        if val < min_ord: min_ord = val
        if val > max_ord: max_ord = val
    return avg_shap, min_ord, max_ord

def close_uc(gens):
    s = set(gens)
    changed = True
    while changed:
        changed = False
        lst = list(s)
        for a in lst:
            for b in lst:
                u = a | b
                if u not in s: s.add(u); changed = True
    return tuple(sorted(s))

# 1. ALL 3-bit UC families
fams3 = []
for mask in range(1, 1 << 8):
    elems = [x for x in range(8) if (mask >> x) & 1]
    if len(elems) < 2: continue
    if all(((mask >> (a | b)) & 1) for a in elems for b in elems):
        fams3.append(elems)

min_s, min_o, min_mo = 2.0, 2.0, 2.0
wit_s = None
for f in fams3:
    a, mn, mx = shapley_entropy_avg_p(f, 3)
    if a < min_s: min_s = a; wit_s = (f, a, mn, mx)
    if mn < min_o: min_o = mn
    if mx < min_mo: min_mo = mx
print(f"[ALL 3-bit UC (M={len(fams3)})] min Shapley={min_s:.6f}, min worst-order={min_o:.6f}, min best-order={min_mo:.6f}")
print(f"   worst Shapley wit: {wit_s}")

# 2. 4-bit UC families (2000 unique)
rng = random.Random(42)
fams4 = set()
for _ in range(10000):
    gens = rng.sample(range(16), rng.choice([2,3,4,5]))
    if rng.random() < 0.7: gens[0] = 0
    f = close_uc(gens)
    if len(f) >= 2: fams4.add(f)
min_s, min_o, min_mo = 2.0, 2.0, 2.0; wit_s = None
for f in fams4:
    a, mn, mx = shapley_entropy_avg_p(f, 4)
    if a < min_s: min_s = a; wit_s = (f, a, mn, mx)
    if mn < min_o: min_o = mn
    if mx < min_mo: min_mo = mx
print(f"[4-bit UC (M={len(fams4)})] min Shapley={min_s:.6f}, min worst-order={min_o:.6f}, min best-order={min_mo:.6f}")
print(f"   worst Shapley wit: |F|={len(wit_s[0])}, shap={wit_s[1]:.6f}, best_ord={wit_s[3]:.6f}, F={wit_s[0]}")

# 3. 5-bit UC families (1500 unique, biased toward low max_p)
fams5 = set()
for _ in range(15000):
    gens = rng.sample(range(32), rng.choice([2,3,4,5,6]))
    if rng.random() < 0.7: gens[0] = 0
    f = close_uc(gens)
    if len(f) >= 2: fams5.add(f)
# Test 600 lowest max_p
scored5 = sorted([(max(sum(1 for e in f if (e>>b)&1)/len(f) for b in range(5)), f) for f in fams5])[:600]
min_s, min_o, min_mo = 2.0, 2.0, 2.0; wit_s = None; wit_mo = None
for _, f in scored5:
    a, mn, mx = shapley_entropy_avg_p(f, 5)
    if a < min_s: min_s = a; wit_s = (f, a, mn, mx)
    if mn < min_o: min_o = mn
    if mx < min_mo: min_mo = mx; wit_mo = (f, a, mn, mx)
print(f"[5-bit UC top-600 sharpest] min Shapley={min_s:.6f}, min worst-order={min_o:.6f}, min best-order={min_mo:.6f}")
print(f"   worst Shapley wit: |F|={len(wit_s[0])}, shap={wit_s[1]:.6f}, best_ord={wit_s[3]:.6f}")
print(f"   worst best-ord wit: |F|={len(wit_mo[0])}, shap={wit_mo[1]:.6f}, best_ord={wit_mo[3]:.6f}")
