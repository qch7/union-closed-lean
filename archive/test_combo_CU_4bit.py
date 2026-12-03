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

def H_exact_union(a, b):
    N = len(a)
    u = np.zeros(N)
    nz_a = np.nonzero(a > 1e-15)[0]
    nz_b = np.nonzero(b > 1e-15)[0]
    for i in nz_a:
        for j in nz_b:
            u[i | j] += a[i] * b[j]
    p = u[u > 1e-15]
    return float(-np.sum(p * np.log2(p)))

def H_np(a):
    p = a[a > 1e-15]
    return float(-np.sum(p * np.log2(p)))

def closure(seeds):
    s = set(seeds); ch = True
    while ch:
        ch = False; lst = list(s)
        for x in lst:
            for y in lst:
                u = x | y
                if u not in s: s.add(u); ch = True
    return tuple(sorted(s))

rng = np.random.default_rng(42)
fs = set()
for a in range(16):
    for b in range(a + 1, 16):
        fs.add(closure([a, b]))
        for c in range(b + 1, 16):
            cl = closure([a, b, c])
            if len(cl) <= 8: fs.add(cl)
for _ in range(1500):
    fs.add(closure(rng.choice(16, size=4, replace=False).tolist()))
all4 = []
for cl in fs:
    if len(cl) < 2: continue
    v = np.zeros(16)
    for x in cl: v[x] = 1.0 / len(cl)
    p = np.array([sum(v[u] for u in range(16) if (u >> (3 - j)) & 1) for j in range(4)])
    all4.append((cl, v, H_np(v), p))
all4.sort(key=lambda x: x[3].sum() / max(x[2], 0.1))
pool = all4[:120]
p0_ones = [f for f in all4 if f[3][0] > 0.999 and f not in pool]
p0_ones.sort(key=lambda x: x[3][1:].sum())
pool += p0_ones[:60]

M = len(pool)
H = np.array([f[2] for f in pool])
P = np.array([f[3] for f in pool])
C = np.zeros((M, M))
U = np.zeros((M, M))
for i in range(M):
    for j in range(i, M):
        C[i, j] = C[j, i] = C_pair_np(pool[i][1], pool[j][1], 4)
        U[i, j] = U[j, i] = H_exact_union(pool[i][1], pool[j][1])

D_max = np.maximum(C, U)
ii, jj = np.where(np.triu(D_max <= np.minimum(H[:, None], H[None, :]) + 1e-12))
best = 9.0; wit = None
for i, j in zip(ii.tolist(), jj.tolist()):
    Hi, Hj = H[i], H[j]
    Pi, Pj = P[i], P[j]
    lo = np.zeros(M); hi = np.ones(M)
    for D in (C, U):
        for a, b in [(D[i, :] - Hi, D[j, :] - Hj), (D[i, :] - H, D[j, :] - H)]:
            bad = (a > 1e-12) & (b > 1e-12)
            lo = np.where(bad, 2.0, lo)
            m1 = (a > 1e-12) & (b <= 1e-12)
            lo = np.where(m1, np.maximum(lo, a / np.where(m1, a - b, 1.0)), lo)
            m2 = (a <= 1e-12) & (b > 1e-12)
            hi = np.where(m2, np.minimum(hi, a / np.where(m2, a - b, 1.0)), hi)
    ks = np.nonzero(lo < hi - 1e-9)[0]
    if len(ks) == 0: continue
    for q_arr in (lo[ks] + 1e-6, hi[ks] - 1e-6, 0.5*(lo[ks] + hi[ks])):
        P1 = (1.0 - q_arr)[:, None] * Pi[None, :] + q_arr[:, None] * Pj[None, :]
        Pk = P[ks]
        ts = np.linspace(0.0, 0.5, 26)[None, :, None]
        mix = (1.0 - ts) * Pk[:, None, :] + ts * P1[:, None, :]
        vals = np.maximum(ts[:, :, 0], mix.max(axis=2))
        good = np.nonzero(vals.min(axis=1) < best - 1e-9)[0]
        for g in good:
            k = int(ks[g]); q1 = float(q_arr[g]); p1v = P1[g]; pkv = Pk[g]
            cands = [0.0, 0.5]
            for c1 in range(4):
                denom = 1.0 - (p1v[c1] - pkv[c1])
                if abs(denom) > 1e-12:
                    t = pkv[c1] / denom
                    if 0.0 <= t <= 0.5: cands.append(t)
                for c2 in range(c1 + 1, 4):
                    denom = (p1v[c1] - pkv[c1]) - (p1v[c2] - pkv[c2])
                    if abs(denom) > 1e-12:
                        t = (pkv[c2] - pkv[c1]) / denom
                        if 0.0 <= t <= 0.5: cands.append(t)
            for t in cands:
                val = max(t, t * min(q1, 1.0 - q1), float(((1.0 - t) * pkv + t * p1v).max()))
                if val < best - 1e-12:
                    best = val; wit = (i, j, k, q1, t, p1v, pkv)

print(f"[4-BIT UC: BOTH C AND EXACT H(A U B)] pairs={len(ii)} | MIN max_p = {best:.6f}")
if wit:
    i, j, k, q1, t, P1, Pk = wit
    print(f"   X={pool[i][0]} (p={np.round(P[i],4)}, H={H[i]:.4f})")
    print(f"   Y={pool[j][0]} (p={np.round(P[j],4)}, H={H[j]:.4f})")
    print(f"   Z={pool[k][0]} (p={np.round(P[k],4)}, H={H[k]:.4f})")
    print(f"   p1={t:.4f}, q1={q1:.4f}, p_leaf={np.round((1-t)*Pk + t*P1, 5)}")
