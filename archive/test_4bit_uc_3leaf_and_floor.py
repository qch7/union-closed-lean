import math, numpy as np

def h2(p):
    if p <= 0.0 or p >= 1.0: return 0.0
    return -p*math.log2(p) - (1.0-p)*math.log2(1.0-p)

def C_pair_np(a, b, n):
    if n == 0: return 0.0
    h = 1 << (n - 1)
    a0, a1 = a[:h], a[h:]
    b0, b1 = b[:h], b[h:]
    pa = a1.sum(); pb = b1.sum()
    mx = max(pa, pb); mn = min(pa, pb)
    res = h2(mx)
    if 1.0 - mx > 1e-15:
        res += (1.0 - mx) * C_pair_np(a0 / (1.0 - pa), b0 / (1.0 - pb), n - 1)
    if pb - pa > 1e-15:
        res += (pb - pa) * C_pair_np(a0 / (1.0 - pa), b1 / pb, n - 1)
    if pa - pb > 1e-15:
        res += (pa - pb) * C_pair_np(a1 / pa, b0 / (1.0 - pb), n - 1)
    if mn > 1e-15:
        res += mn * C_pair_np(a1 / pa, b1 / pb, n - 1)
    return res

def H_np(a):
    p = a[a > 1e-15]
    return float(-np.sum(p * np.log2(p)))

# Generate a rich, diverse set of 4-bit UC families:
# ALL UC families of size 2, 3, 4, 5, plus random UC closures of sizes 6..12!
def closure(seeds):
    s = set(seeds)
    changed = True
    while changed:
        changed = False
        lst = list(s)
        for x in lst:
            for y in lst:
                u = x | y
                if u not in s:
                    s.add(u); changed = True
    return tuple(sorted(s))

rng = np.random.default_rng(42)
fams_set = set()
# All size-2 and size-3 UC families on 4 bits:
for a in range(16):
    for b in range(a + 1, 16):
        fams_set.add(closure([a, b]))
        for c in range(b + 1, 16):
            cl = closure([a, b, c])
            if len(cl) <= 8:
                fams_set.add(cl)
# Plus random 4-seed closures:
for _ in range(1500):
    seeds = rng.choice(16, size=4, replace=False).tolist()
    fams_set.add(closure(seeds))

# Filter to diverse representative pool of ~220 families (prioritizing low sum(p), high bit-1=1, etc.)
all_fams = []
for cl in fams_set:
    if len(cl) < 2: continue
    v = np.zeros(16)
    for x in cl: v[x] = 1.0 / len(cl)
    p = np.array([sum(v[u] for u in range(16) if (u >> (3 - j)) & 1) for j in range(4)])
    all_fams.append((cl, v, H_np(v), p))

print(f"Generated {len(all_fams)} distinct 4-bit UC families.")
# Pick 160 sharpest families: 80 with lowest sum(p)/H + 40 with p[0]==1 and lowest sum(p[1:]) + 40 random
all_fams.sort(key=lambda x: x[3].sum() / max(x[2], 0.1))
pool = all_fams[:80]
p0_ones = [f for f in all_fams if f[3][0] > 0.999 and f not in pool]
p0_ones.sort(key=lambda x: x[3][1:].sum())
pool += p0_ones[:50]
# Also add families with lowest max(p)
by_mp = sorted([f for f in all_fams if f not in pool], key=lambda x: x[3].max())
pool += by_mp[:50]

M = len(pool)
H = np.array([f[2] for f in pool])
P = np.array([f[3] for f in pool])
C = np.zeros((M, M))
for i in range(M):
    for j in range(i, M):
        c = C_pair_np(pool[i][1], pool[j][1], 4)
        C[i, j] = C[j, i] = c

valid_pairs = [(i, j) for i in range(M) for j in range(M) if C[i, j] <= min(H[i], H[j]) + 1e-12]
print(f"Pool M={M}, valid (X,Y) pairs={len(valid_pairs)}")

best_J = 9.0; wit_J = None
best_sym = 9.0; wit_sym = None

# Vectorized inner loop over k!
for i, j in valid_pairs:
    Hi, Hj = H[i], H[j]
    Pi, Pj = P[i], P[j]
    a1 = C[i, :] - Hi; b1 = C[j, :] - Hj
    a2 = C[i, :] - H;  b2 = C[j, :] - H
    # Quick mask: both a1,b1 > 0 or both a2,b2 > 0 => impossible
    ok = ~(((a1 > 1e-12) & (b1 > 1e-12)) | ((a2 > 1e-12) & (b2 > 1e-12)))
    ks = np.nonzero(ok)[0]
    for k in ks:
        lo, hi = 0.0, 1.0
        for a, b in [(a1[k], b1[k]), (a2[k], b2[k])]:
            if a > 1e-12 and b <= 1e-12:
                lo = max(lo, a / (a - b))
            elif a <= 1e-12 and b > 1e-12:
                hi = min(hi, a / (a - b))
        if lo > hi - 1e-9: continue
        Pk = P[k]
        for q1 in (lo + 1e-6, hi - 1e-6, 0.5*(lo+hi)):
            if q1 < 0.0 or q1 > 1.0: continue
            P1 = (1.0 - q1) * Pi + q1 * Pj
            # SymProd at p1 = 0.5
            sv = max(0.5 * q1, float((0.5 * Pk + 0.5 * P1).max()))
            if sv < best_sym - 1e-12:
                best_sym = sv; wit_sym = (i, j, k, q1, P1, Pk)
            # Single-order J: optimize p1 in [0, 0.5]
            # Fast check: if min_c? No, exact check on grid + intersections
            cands = [0.0, 0.25, 0.35, 0.40, 0.45, 0.5]
            for c1 in range(4):
                denom = 1.0 - (P1[c1] - Pk[c1])
                if abs(denom) > 1e-12:
                    t = Pk[c1] / denom
                    if 0.0 <= t <= 0.5: cands.append(t)
                for c2 in range(c1 + 1, 4):
                    denom = (P1[c1] - Pk[c1]) - (P1[c2] - Pk[c2])
                    if abs(denom) > 1e-12:
                        t = (Pk[c2] - Pk[c1]) / denom
                        if 0.0 <= t <= 0.5: cands.append(t)
            for t in cands:
                val = max(t, t * q1, float(((1.0 - t) * Pk + t * P1).max()))
                if val < best_J - 1e-12:
                    best_J = val; wit_J = (i, j, k, q1, t, P1, Pk)

print(f"\n4-BIT UC 3-LEAF TENSOR TRIPLES:")
print(f"  1) Single-order J_n: MIN max_p = {best_J:.6f}")
if wit_J:
    i, j, k, q1, t, P1, Pk = wit_J
    print(f"     X={pool[i][0]} (p={np.round(P[i],4)}, H={H[i]:.4f})")
    print(f"     Y={pool[j][0]} (p={np.round(P[j],4)}, H={H[j]:.4f})")
    print(f"     Z={pool[k][0]} (p={np.round(P[k],4)}, H={H[k]:.4f})")
    print(f"     p1={t:.4f}, q1={q1:.4f}, p_leaf={np.round((1-t)*Pk + t*P1, 5)}")

print(f"  2) Symmetrized Product (p1=0.5): MIN max (p0+p1)/2 = {best_sym:.6f}")
if wit_sym:
    i, j, k, q1, P1, Pk = wit_sym
    print(f"     X={pool[i][0]} (p={np.round(P[i],4)}, H={H[i]:.4f})")
    print(f"     Y={pool[j][0]} (p={np.round(P[j],4)}, H={H[j]:.4f})")
    print(f"     Z={pool[k][0]} (p={np.round(P[k],4)}, H={H[k]:.4f})")
    print(f"     q1={q1:.4f}, avg_p={np.round(0.5*Pk + 0.5*P1, 5)}")
