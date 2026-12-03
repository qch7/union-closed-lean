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

def I_pair_np(a, b, n):
    if n == 0: return 0.0
    h = 1 << (n - 1)
    a0, a1 = a[:h], a[h:]
    b0, b1 = b[:h], b[h:]
    pa = a1.sum(); pb = b1.sum()
    res = h2(pa + pb - pa * pb)
    if (1.0 - pa) * (1.0 - pb) > 1e-15:
        res += (1.0 - pa) * (1.0 - pb) * I_pair_np(a0 / (1.0 - pa), b0 / (1.0 - pb), n - 1)
    if (1.0 - pa) * pb > 1e-15:
        res += (1.0 - pa) * pb * I_pair_np(a0 / (1.0 - pa), b1 / pb, n - 1)
    if pa * (1.0 - pb) > 1e-15:
        res += pa * (1.0 - pb) * I_pair_np(a1 / pa, b0 / (1.0 - pb), n - 1)
    if pa * pb > 1e-15:
        res += pa * pb * I_pair_np(a1 / pa, b1 / pb, n - 1)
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

uc_fams = []
for mask in range(1, 256):
    elems = [u for u in range(8) if (mask >> u) & 1]
    if len(elems) < 2: continue
    ok = True
    for x in elems:
        for y in elems:
            if not ((mask >> (x | y)) & 1):
                ok = False; break
        if not ok: break
    if ok:
        v = np.zeros(8)
        for x in elems: v[x] = 1.0 / len(elems)
        uc_fams.append((elems, v))

M = len(uc_fams)
H = np.array([H_np(v) for _, v in uc_fams])
P = np.zeros((M, 3))
for i, (_, v) in enumerate(uc_fams):
    for j in range(3):
        P[i, j] = sum(v[u] for u in range(8) if (u >> (2 - j)) & 1)

C = np.zeros((M, M))
I_ch = np.zeros((M, M))
U_ex = np.zeros((M, M))
for i in range(M):
    for j in range(i, M):
        C[i, j] = C[j, i] = C_pair_np(uc_fams[i][1], uc_fams[j][1], 3)
        I_ch[i, j] = I_ch[j, i] = I_pair_np(uc_fams[i][1], uc_fams[j][1], 3)
        U_ex[i, j] = U_ex[j, i] = H_exact_union(uc_fams[i][1], uc_fams[j][1])

def test_3leaf_fast(name, mats, include_self=False):
    D_max = np.maximum.reduce(mats)
    # Only unordered pairs (i <= j) since q1 <-> 1-q1 covers (j, i)!
    ii, jj = np.where(np.triu(D_max <= np.minimum(H[:, None], H[None, :]) + 1e-12))
    best = 9.0; wit = None
    # Vectorize over k in [0..M-1] for each (i, j)
    for i, j in zip(ii.tolist(), jj.tolist()):
        Hi, Hj = H[i], H[j]
        Pi, Pj = P[i], P[j]
        lo = np.zeros(M); hi = np.ones(M)
        for D in mats:
            for a, b in [(D[i, :] - Hi, D[j, :] - Hj), (D[i, :] - H, D[j, :] - H)]:
                bad = (a > 1e-12) & (b > 1e-12)
                lo = np.where(bad, 2.0, lo)
                m1 = (a > 1e-12) & (b <= 1e-12)
                lo = np.where(m1, np.maximum(lo, a / np.where(m1, a - b, 1.0)), lo)
                m2 = (a <= 1e-12) & (b > 1e-12)
                hi = np.where(m2, np.minimum(hi, a / np.where(m2, a - b, 1.0)), hi)
        ks = np.nonzero(lo < hi - 1e-9)[0]
        if len(ks) == 0: continue
        # Check q1 at lo+1e-6, hi-1e-6, mid
        for q_arr in (lo[ks] + 1e-6, hi[ks] - 1e-6, 0.5*(lo[ks] + hi[ks])):
            # Check BOTH (q1 = q, P1 = (1-q)Pi + q Pj) AND (q1 = 1-q, same P1, smaller p1*q1)!
            P1 = (1.0 - q_arr)[:, None] * Pi[None, :] + q_arr[:, None] * Pj[None, :]
            Pk = P[ks] # (K, 3)
            q_eff = np.minimum(q_arr, 1.0 - q_arr)
            # Quick lower bound: min over t in [0, 0.5] of max_c ((1-t)Pk[c] + t P1[c])
            # Vectorized grid of 21 t values in [0, 0.5] first to filter!
            ts = np.linspace(0.0, 0.5, 26)[None, :, None] # (1, T, 1)
            mix = (1.0 - ts) * Pk[:, None, :] + ts * P1[:, None, :] # (K, T, 3)
            vals = np.maximum(ts[:, :, 0], mix.max(axis=2)) # (K, T)
            # Only refine entries with vals.min() < best
            mins = vals.min(axis=1)
            good = np.nonzero(mins < best - 1e-9)[0]
            for g in good:
                k = int(ks[g]); q1 = float(q_arr[g]); p1v = P1[g]; pkv = Pk[g]
                cands = [0.0, 0.5]
                for c1 in range(3):
                    denom = 1.0 - (p1v[c1] - pkv[c1])
                    if abs(denom) > 1e-12:
                        t = pkv[c1] / denom
                        if 0.0 <= t <= 0.5: cands.append(t)
                    for c2 in range(c1 + 1, 3):
                        denom = (p1v[c1] - pkv[c1]) - (p1v[c2] - pkv[c2])
                        if abs(denom) > 1e-12:
                            t = (pkv[c2] - pkv[c1]) / denom
                            if 0.0 <= t <= 0.5: cands.append(t)
                for t in cands:
                    if include_self:
                        D = mats[-1]
                        H1_r = (1-q1)*Hi + q1*Hj
                        self_u1 = (1-q1)**2 * D[i,i] + 2*q1*(1-q1)*D[i,j] + q1**2 * D[j,j]
                        if self_u1 > H1_r + 1e-12: continue
                        cross_r = (1-q1)*D[i,k] + q1*D[j,k]
                        self_root = (1-t)**2 * D[k,k] + 2*t*(1-t)*cross_r + t**2 * self_u1
                        H_root = (1-t)*H[k] + t*H1_r
                        if self_root > H_root + 1e-12: continue
                    val = max(t, t * min(q1, 1.0 - q1), float(((1.0 - t) * pkv + t * p1v).max()))
                    if val < best - 1e-12:
                        best = val; wit = (i, j, k, q1, t, p1v, pkv)
    print(f"[{name}] pairs={len(ii)} | MIN max_p = {best:.6f}", flush=True)
    if wit:
        i, j, k, q1, t, P1, Pk = wit
        print(f"   X={uc_fams[i][0]}, Y={uc_fams[j][0]}, Z={uc_fams[k][0]} | p1={t:.4f}, q1={q1:.4f}, p_leaf={np.round((1-t)*Pk + t*P1, 5)}", flush=True)

test_3leaf_fast("Comonotonic C only (J_n)", [C], include_self=False)
test_3leaf_fast("Indep chain-rule I_ch only (I_n)", [I_ch], include_self=False)
test_3leaf_fast("Indep chain-rule I_ch + self-union", [I_ch], include_self=True)
test_3leaf_fast("BOTH C and I_ch (J_n cap I_n)", [C, I_ch], include_self=False)
test_3leaf_fast("BOTH C and I_ch + self-union", [C, I_ch], include_self=True)
test_3leaf_fast("BOTH C and EXACT H(A U B) + self-union", [C, U_ex], include_self=True)
