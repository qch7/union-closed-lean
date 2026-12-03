import math, numpy as np

def h_s(x):
    if x <= 1e-15 or x >= 1-1e-15: return 0.0
    return -x*math.log2(x) - (1-x)*math.log2(1-x)

def calc_SH_fast(mask, n):
    N = 1 << n
    elems = [u for u in range(N) if (mask >> u) & 1]
    M = len(elems)
    if M <= 1:
        if M == 0: return 0.0, 0.0, np.zeros(n), np.zeros(n)
        u = elems[0]
        p = np.array([(u >> (n - 1 - k)) & 1 for k in range(n)], dtype=float)
        return 0.0, 0.0, p, np.zeros(n)
    arr = np.array(elems, dtype=np.int64)
    bits = np.stack([((arr >> (n - 1 - k)) & 1) for k in range(n)], axis=1)
    p = bits.mean(axis=0)
    Hs = np.zeros(n)
    for k in range(n):
        if k == 0: Hs[k] = h_s(float(p[0]))
        else:
            pref = arr >> (n - k)
            # pref is ALREADY sorted because elems is sorted!!
            changes = np.concatenate([[0], np.where(pref[1:] != pref[:-1])[0] + 1, [M]])
            Hk = 0.0
            for a, b in zip(changes[:-1], changes[1:]):
                cnt = b - a
                if cnt <= 1: continue
                ones = int(bits[a:b, k].sum())
                if 0 < ones < cnt: Hk += (cnt / M) * h_s(ones / cnt)
            Hs[k] = Hk
    return float(p @ Hs), float(Hs.sum()), p, Hs

# 1. EXHAUSTIVE over ALL pairs (A0, A1) of 3-bit UC families with A0 u A1 subset A1!
print("=== 1. EXHAUSTIVE ALL pairs (A0, A1) of 3-bit UC families with A0 u A1 subset A1 ===", flush=True)
def is_uc(mask, N):
    elems = [u for u in range(N) if (mask >> u) & 1]
    for a in elems:
        for b in elems:
            if not ((mask >> (a | b)) & 1): return False
    return True

uc3 = [m for m in range(1, 256) if is_uc(m, 8)]
stats3 = {m: calc_SH_fast(m, 3) for m in uc3}
elems3 = {m: [u for u in range(8) if (m >> u) & 1] for m in uc3}

min_cind = 9.0; worst_cind = None
min_eq_KH = 9.0; worst_eq = None
count_pairs = 0
for m0 in uc3:
    e0 = elems3[m0]; sz0 = len(e0)
    S0, H0, p0, Hv0 = stats3[m0]
    for m1 in uc3:
        e1 = elems3[m1]; sz1 = len(e1)
        # Check A0 u A1 subset A1!
        ok = True
        for a in e0:
            for b in e1:
                if not ((m1 >> (a | b)) & 1):
                    ok = False; break
            if not ok: break
        if not ok: continue
        count_pairs += 1
        S1, H1, p1, Hv1 = stats3[m1]
        q1 = sz1 / (sz0 + sz1)
        K = float(np.sum(p1 * Hv0 + p0 * Hv1))
        cind = (q1 * h_s(q1) + q1 * (1 - q1) * K) / (h_s(q1) + q1 * (1 - q1) * (H0 + H1))
        if cind < min_cind:
            min_cind = cind; worst_cind = (m0, m1, q1, H0, H1, K, p0, p1)
        if sz0 == sz1 and H0 + H1 > 1e-9:
            rKH = K / (H0 + H1)
            if rKH < min_eq_KH:
                min_eq_KH = rKH; worst_eq = (m0, m1, H0, K, p0, p1)

print(f"  Total valid UC pairs on n=3: {count_pairs}")
print(f"  EXHAUSTIVE MIN c_ind (n=4 UC families!) = {min_cind:.6f}")
m0, m1, q1, H0, H1, K, p0, p1 = worst_cind
print(f"    worst c_ind: |A0|={len(elems3[m0])}, |A1|={len(elems3[m1])}, q1={q1:.4f}, H0={H0:.3f}, H1={H1:.3f}, K={K:.3f}")
print(f"    A0={[bin(u)[2:].zfill(3) for u in elems3[m0]]}, A1={[bin(u)[2:].zfill(3) for u in elems3[m1]]}")
print(f"  EXHAUSTIVE MIN K/(H0+H1) for |A0|==|A1| (M->inf limit!) = {min_eq_KH:.6f}")
m0, m1, H0, K, p0, p1 = worst_eq
print(f"    worst eq: |A0|=|A1|={len(elems3[m0])}, H0={H0:.3f}, K={K:.3f}, p0={np.round(p0,3)}, p1={np.round(p1,3)}")
print(f"    A0={[bin(u)[2:].zfill(3) for u in elems3[m0]]}, A1={[bin(u)[2:].zfill(3) for u in elems3[m1]]}")

# 2. Check LARGE M->inf: what if we take |A0| == |A1| on n = 4 (random 4-bit UC pairs with A0 u A1 subset A1)?!
print("\n=== 2. 4-bit UC pairs (A0, A1) with A0 u A1 subset A1 (testing BOTH c_ind AND |A0|==|A1| K/(H0+H1)!) ===", flush=True)
rng = np.random.default_rng(7)
uc4_set = set()
for _ in range(15000):
    k = rng.integers(1, 7)
    gens = rng.choice(16, size=k, replace=False)
    mask = 1 if rng.random() < 0.7 else 0
    for g in gens:
        cur = [u for u in range(16) if (mask >> u) & 1]
        mask |= (1 << g)
        for c in cur: mask |= (1 << (c | g))
    if mask > 0: uc4_set.add(mask)
uc4 = list(uc4_set)
# Filter to 600 diverse 4-bit UC families (including all chains, small ones, etc.)
stats4 = {m: calc_SH_fast(m, 4) for m in uc4}
# Sort by S/H ascending and take 400 lowest S/H + 200 random!
uc4_sorted = sorted(uc4, key=lambda m: stats4[m][0]/max(stats4[m][1], 1e-9))
sel4 = list(dict.fromkeys(uc4_sorted[:400] + list(rng.choice(uc4, size=min(200, len(uc4)), replace=False))))
elems4 = {m: [u for u in range(16) if (m >> u) & 1] for m in sel4}

min_cind4 = 9.0; worst4 = None
min_eq4 = 9.0; worst_eq4 = None
cnt4 = 0
for m0 in sel4:
    e0 = elems4[m0]; sz0 = len(e0)
    S0, H0, p0, Hv0 = stats4[m0]
    for m1 in sel4:
        e1 = elems4[m1]; sz1 = len(e1)
        # Fast check: max(e0) | max(e1) in m1?
        ok = True
        for a in e0:
            for b in e1:
                if not ((m1 >> (a | b)) & 1):
                    ok = False; break
            if not ok: break
        if not ok: continue
        cnt4 += 1
        S1, H1, p1, Hv1 = stats4[m1]
        q1 = sz1 / (sz0 + sz1)
        K = float(np.sum(p1 * Hv0 + p0 * Hv1))
        cind = (q1 * h_s(q1) + q1 * (1 - q1) * K) / (h_s(q1) + q1 * (1 - q1) * (H0 + H1))
        if cind < min_cind4:
            min_cind4 = cind; worst4 = (m0, m1, q1, H0, H1, K, p0, p1)
        if sz0 == sz1 and H0 + H1 > 1e-9:
            rKH = K / (H0 + H1)
            if rKH < min_eq4:
                min_eq4 = rKH; worst_eq4 = (m0, m1, H0, K, p0, p1)

print(f"  Valid 4-bit UC pairs checked: {cnt4}")
print(f"  MIN c_ind (n=5 UC families!) = {min_cind4:.6f}")
if worst4:
    m0, m1, q1, H0, H1, K, p0, p1 = worst4
    print(f"    worst c_ind: |A0|={len(elems4[m0])}, |A1|={len(elems4[m1])}, q1={q1:.4f}, H0={H0:.3f}, H1={H1:.3f}, K={K:.3f}")
    print(f"    p0={np.round(p0,3)}, p1={np.round(p1,3)}")
print(f"  MIN K/(H0+H1) for |A0|==|A1| (n=4 M->inf limit!) = {min_eq4:.6f}")
if worst_eq4:
    m0, m1, H0, K, p0, p1 = worst_eq4
    print(f"    worst eq: |A0|=|A1|={len(elems4[m0])}, H0={H0:.3f}, K={K:.3f}, p0={np.round(p0,3)}, p1={np.round(p1,3)}")
    print(f"    A0={[bin(u)[2:].zfill(4) for u in elems4[m0]]}")
    print(f"    A1={[bin(u)[2:].zfill(4) for u in elems4[m1]]}")
