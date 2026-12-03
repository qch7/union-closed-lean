import math, numpy as np, torch

def eval_C_H_single(p0, p1, m):
    N = 1 << m
    C = np.zeros((N, N), dtype=np.float64)
    H0 = -float(np.sum(p0[p0 > 0] * np.log2(p0[p0 > 0])))
    H1 = -float(np.sum(p1[p1 > 0] * np.log2(p1[p1 > 0])))
    m0 = [None] * (m + 1); m1 = [None] * (m + 1)
    m0[m] = p0; m1[m] = p1
    for k in range(m - 1, -1, -1):
        m0[k] = m0[k + 1].reshape(1 << k, 2).sum(axis=1)
        m1[k] = m1[k + 1].reshape(1 << k, 2).sum(axis=1)
    for k in range(m - 1, -1, -1):
        K = 1 << k
        q0 = np.where(m0[k] > 1e-15, m0[k + 1].reshape(K, 2)[:, 1] / np.where(m0[k] > 1e-15, m0[k], 1.0), 0.0)
        q1 = np.where(m1[k] > 1e-15, m1[k + 1].reshape(K, 2)[:, 1] / np.where(m1[k] > 1e-15, m1[k], 1.0), 0.0)
        x = q0[:, None]; y = q1[None, :]
        mx = np.maximum(x, y); mn = np.minimum(x, y)
        hb = np.where((mx < 1e-12) | (mx > 1.0 - 1e-12), 0.0,
                      -np.clip(mx, 1e-12, 1-1e-12)*np.log2(np.clip(mx, 1e-12, 1-1e-12))
                      -np.clip(1-mx, 1e-12, 1-1e-12)*np.log2(np.clip(1-mx, 1e-12, 1-1e-12)))
        C4 = C.reshape(K, 2, K, 2)
        C = hb + (1-mx)*C4[:,0,:,0] + np.maximum(y-x,0.0)*C4[:,0,:,1] + np.maximum(x-y,0.0)*C4[:,1,:,0] + mn*C4[:,1,:,1]
    return float(C[0, 0]), H0, H1

def min_mix_maxp(p0, p1):
    # min_{q in [0, 1]} max_j ((1-q)*p0[j] + q*p1[j])
    # Also min_{q in [0, 1/2]} max(q, max_j ((1-q)*p0[j] + q*p1[j]))
    # Exact LP / piecewise linear min over q in [0, 1]: check endpoints + all pairwise intersections!
    cand_q = [0.0, 0.5, 1.0]
    m = len(p0)
    for i in range(m):
        for j in range(i + 1, m):
            d = (p1[i] - p0[i]) - (p1[j] - p0[j])
            if abs(d) > 1e-12:
                q = (p0[j] - p0[i]) / d
                if 0.0 < q < 1.0: cand_q.append(q)
        # intersection with y = q:
        d = 1.0 - (p1[i] - p0[i])
        if abs(d) > 1e-12:
            q = p0[i] / d
            if 0.0 < q < 1.0: cand_q.append(q)
    best_suf = 9.0; best_q_suf = 0.5
    best_full = 9.0; best_q_full = 0.5
    for q in cand_q:
        pm = (1 - q) * p0 + q * p1
        ms = float(pm.max())
        if ms < best_suf: best_suf = ms; best_q_suf = q
        mf = max(q, ms)
        if mf < best_full: best_full = mf; best_q_full = q
    return best_suf, best_q_suf, best_full, best_q_full

# 1. EXHAUSTIVE over ALL pairs of 3-bit UC families (121 x 121 = 14,641 pairs)!
def is_uc(mask, N):
    elems = [u for u in range(N) if (mask >> u) & 1]
    for a in elems:
        for b in elems:
            if not ((mask >> (a | b)) & 1): return False
    return True

uc3 = [m for m in range(1, 256) if is_uc(m, 8)]
bmat3 = np.array([[(u >> (2 - k)) & 1 for k in range(3)] for u in range(8)], dtype=np.float64)
dist3 = {}
pvec3 = {}
for m in uc3:
    elems = [u for u in range(8) if (m >> u) & 1]
    v = np.zeros(8); v[elems] = 1.0 / len(elems)
    dist3[m] = v; pvec3[m] = v @ bmat3

best_suf = 9.0; best_full = 9.0; w_suf = None; w_full = None
best_strict_suf = 9.0; w_ss = None
for m0 in uc3:
    for m1 in uc3:
        bs, qs, bf, qf = min_mix_maxp(pvec3[m0], pvec3[m1])
        if bs >= best_suf and bf >= best_full and bs >= best_strict_suf:
            continue
        C, H0, H1 = eval_C_H_single(dist3[m0], dist3[m1], 3)
        if C <= min(H0, H1) + 1e-9:
            if bs < best_suf: best_suf = bs; w_suf = (m0, m1, qs, C, H0, H1)
            if bf < best_full: best_full = bf; w_full = (m0, m1, qf, C, H0, H1)
        if C < min(H0, H1) - 1e-7:
            if bs < best_strict_suf: best_strict_suf = bs; w_ss = (m0, m1, qs, C, H0, H1)

print("=== EXHAUSTIVE n=3 UC pairs with C(F0, F1) <= min(H0, H1) ===")
print(f"  MIN suffix max_p (C <= min): {best_suf:.6f} | q={w_suf[2]:.4f}, C={w_suf[3]:.5f}, H0={w_suf[4]:.5f}, H1={w_suf[5]:.5f}")
print(f"    p0={np.round(pvec3[w_suf[0]],4)}, p1={np.round(pvec3[w_suf[1]],4)}")
print(f"  MIN full max(q,p) (C <= min): {best_full:.6f} | q={w_full[2]:.4f}")
if w_ss:
    print(f"  MIN suffix max_p (C < min STRICT): {best_strict_suf:.6f} | q={w_ss[2]:.4f}, C={w_ss[3]:.5f}, H0={w_ss[4]:.5f}, H1={w_ss[5]:.5f}")
    print(f"    p0={np.round(pvec3[w_ss[0]],4)}, p1={np.round(pvec3[w_ss[1]],4)}")

# 2. Sample 4-bit UC pairs (especially low sum(p_i) families!)
rng = np.random.default_rng(7)
bmat4 = np.array([[(u >> (3 - k)) & 1 for k in range(4)] for u in range(16)], dtype=np.float64)
uc4_set = set()
for _ in range(25000):
    k = rng.integers(1, 6)
    gens = rng.choice(16, size=k, replace=False)
    mask = 1 if rng.random() < 0.8 else 0
    for g in gens:
        cur = [u for u in range(16) if (mask >> u) & 1]
        mask |= (1 << g)
        for c in cur: mask |= (1 << (c | g))
    if mask > 0: uc4_set.add(mask)
uc4 = list(uc4_set)
dist4 = {}; pvec4 = {}
for m in uc4:
    elems = [u for u in range(16) if (m >> u) & 1]
    v = np.zeros(16); v[elems] = 1.0 / len(elems)
    dist4[m] = v; pvec4[m] = v @ bmat4

# Pick the 350 UC families with SMALLEST sum(p_i) (most misaligned!) + 150 random
uc4_sorted = sorted(uc4, key=lambda m: float(pvec4[m].sum()) if (pvec4[m] > 0).all() else 99.0)
sel4 = list(dict.fromkeys(uc4_sorted[:350] + list(rng.choice(uc4, size=150, replace=False))))
print(f"\n=== Checking {len(sel4)}x{len(sel4)} 4-bit UC pairs (biased to lowest sum(p_i)!) ===", flush=True)
best_suf4 = 9.0; w_suf4 = None
best_strict4 = 9.0; w_st4 = None
for m0 in sel4:
    p0 = pvec4[m0]
    for m1 in sel4:
        p1 = pvec4[m1]
        bs, qs, bf, qf = min_mix_maxp(p0, p1)
        if bs >= min(best_suf4, best_strict4) and bs >= 0.499999:
            continue
        C, H0, H1 = eval_C_H_single(dist4[m0], dist4[m1], 4)
        if C <= min(H0, H1) + 1e-9:
            if bs < best_suf4: best_suf4 = bs; w_suf4 = (m0, m1, qs, C, H0, H1)
        if C < min(H0, H1) - 1e-7:
            if bs < best_strict4: best_strict4 = bs; w_st4 = (m0, m1, qs, C, H0, H1)

print(f"  4-bit UC pairs MIN suffix max_p (C <= min): {best_suf4:.6f}")
if w_suf4:
    m0, m1, qs, C, H0, H1 = w_suf4
    print(f"    q={qs:.4f}, C={C:.5f}, H0={H0:.5f}, H1={H1:.5f}")
    print(f"    p0={np.round(pvec4[m0],4)}, p1={np.round(pvec4[m1],4)}")
    print(f"    F0={[bin(u)[2:].zfill(4) for u in range(16) if (m0>>u)&1]}")
    print(f"    F1={[bin(u)[2:].zfill(4) for u in range(16) if (m1>>u)&1]}")
print(f"  4-bit UC pairs MIN suffix max_p (C < min STRICT): {best_strict4:.6f}")
if w_st4:
    m0, m1, qs, C, H0, H1 = w_st4
    print(f"    q={qs:.4f}, C={C:.5f}, H0={H0:.5f}, H1={H1:.5f}")
    print(f"    p0={np.round(pvec4[m0],4)}, p1={np.round(pvec4[m1],4)}")
