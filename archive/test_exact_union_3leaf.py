import math, numpy as np

def H_np(a):
    p = a[a > 1e-15]
    return float(-np.sum(p * np.log2(p)))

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

def test_exact_union_3leaf(n, fams):
    M = len(fams)
    H = np.array([H_np(v) for _, v in fams])
    P = np.zeros((M, n))
    for i, (_, v) in enumerate(fams):
        for j in range(n):
            P[i, j] = sum(v[u] for u in range(1 << n) if (u >> (n - 1 - j)) & 1)
    U = np.zeros((M, M))
    for i in range(M):
        for j in range(i, M):
            U[i, j] = U[j, i] = H_exact_union(fams[i][1], fams[j][1])

    ii, jj = np.where(np.triu(U <= np.minimum(H[:, None], H[None, :]) + 1e-12))
    best_no_self = 9.0; wit_ns = None
    best_self = 9.0; wit_s = None
    for i, j in zip(ii.tolist(), jj.tolist()):
        Hi, Hj = H[i], H[j]
        Pi, Pj = P[i], P[j]
        lo = np.zeros(M); hi = np.ones(M)
        for a, b in [(U[i, :] - Hi, U[j, :] - Hj), (U[i, :] - H, U[j, :] - H)]:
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
            mins = vals.min(axis=1)
            good = np.nonzero(mins < best_no_self - 1e-9)[0]
            for g in good:
                k = int(ks[g]); q1 = float(q_arr[g]); p1v = P1[g]; pkv = Pk[g]
                cands = [0.0, 0.5]
                for c1 in range(n):
                    denom = 1.0 - (p1v[c1] - pkv[c1])
                    if abs(denom) > 1e-12:
                        t = pkv[c1] / denom
                        if 0.0 <= t <= 0.5: cands.append(t)
                    for c2 in range(c1 + 1, n):
                        denom = (p1v[c1] - pkv[c1]) - (p1v[c2] - pkv[c2])
                        if abs(denom) > 1e-12:
                            t = (pkv[c2] - pkv[c1]) / denom
                            if 0.0 <= t <= 0.5: cands.append(t)
                for t in cands:
                    val = max(t, t * min(q1, 1.0 - q1), float(((1.0 - t) * pkv + t * p1v).max()))
                    if val < best_no_self - 1e-12:
                        best_no_self = val; wit_ns = (i, j, k, q1, t, p1v, pkv)
                    # Check self-union too
                    H1_r = (1-q1)*Hi + q1*Hj
                    self_u1 = (1-q1)**2 * U[i,i] + 2*q1*(1-q1)*U[i,j] + q1**2 * U[j,j]
                    cross_r = (1-q1)*U[i,k] + q1*U[j,k]
                    self_root = (1-t)**2 * U[k,k] + 2*t*(1-t)*cross_r + t**2 * self_u1
                    H_root = (1-t)*H[k] + t*H1_r
                    if self_u1 <= H1_r + 1e-12 and self_root <= H_root + 1e-12:
                        if val < best_self - 1e-12:
                            best_self = val; wit_s = (i, j, k, q1, t, p1v, pkv)
    print(f"[EXACT H(A U B) n={n}, M={M}] pairs={len(ii)}")
    print(f"  cross-only:  MIN max_p = {best_no_self:.6f}")
    if wit_ns:
        i, j, k, q1, t, P1, Pk = wit_ns
        print(f"    X={fams[i][0]}, Y={fams[j][0]}, Z={fams[k][0]} | p1={t:.4f}, q1={q1:.4f}, p_leaf={np.round((1-t)*Pk + t*P1, 5)}")
    print(f"  +self-union: MIN max_p = {best_self:.6f}")
    if wit_s:
        i, j, k, q1, t, P1, Pk = wit_s
        print(f"    X={fams[i][0]}, Y={fams[j][0]}, Z={fams[k][0]} | p1={t:.4f}, q1={q1:.4f}, p_leaf={np.round((1-t)*Pk + t*P1, 5)}")

# 3-bit ALL UC
uc3 = []
for mask in range(1, 256):
    elems = [u for u in range(8) if (mask >> u) & 1]
    if len(elems) < 2: continue
    if all((mask >> (x | y)) & 1 for x in elems for y in elems):
        v = np.zeros(8)
        for x in elems: v[x] = 1.0 / len(elems)
        uc3.append((elems, v))
test_exact_union_3leaf(3, uc3)

# 4-bit diverse UC pool (180 families)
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
pool4 = [(f[0], f[1]) for f in all4[:160]]
test_exact_union_3leaf(4, pool4)
