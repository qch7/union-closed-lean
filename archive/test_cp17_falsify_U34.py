import math
import numpy as np
from scipy.optimize import minimize

def h(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

def D(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return x * (1.0 - x) * math.log2((1.0 - x) / x)

# Test 1: K-root-bit uniform tree with G=2 distinct leaf groups (m1, m2) and arbitrary active mask!
# Branch s has m1 i.i.d. Bern(q1[s]) bits + m2 i.i.d. Bern(q2[s]) bits.
# Uniformity: w_s proportional to active[s] * 2^{m1*h(q1[s]) + m2*h(q2[s])}!
def eval_K_2group(K, m1, m2, q1, q2, active):
    S = 1 << K
    h1 = [h(x) for x in q1]
    h2 = [h(x) for x in q2]
    exps = [m1 * h1[s] + m2 * h2[s] for s in range(S)]
    mx = max(exps[s] for s in range(S) if active[s])
    unnorm = [active[s] * (2.0 ** (exps[s] - mx)) for s in range(S)]
    Z = sum(unnorm)
    w = [u / Z for u in unnorm]

    ps = []
    for j in range(K):
        shift = K - 1 - j
        ps.append(sum(w[s] for s in range(S) if (s >> shift) & 1))
    p_l1 = sum(w[s] * q1[s] for s in range(S))
    p_l2 = sum(w[s] * q2[s] for s in range(S))
    p_max = max(max(ps), p_l1, p_l2)

    w_pref = [{} for _ in range(K + 1)]
    for s in range(S):
        for j in range(K + 1):
            pref = s >> (K - j)
            w_pref[j][pref] = w_pref[j].get(pref, 0.0) + w[s]

    def x_cond(pref, j):
        wt = w_pref[j].get(pref, 0.0)
        if wt <= 1e-15: return 0.0
        return w_pref[j + 1].get((pref << 1) | 1, 0.0) / wt

    deltas = []
    for k in range(K):
        dk = 0.0
        for pref, wt in w_pref[k].items():
            if wt <= 1e-15: continue
            xk = x_cond(pref, k)
            if xk <= 1e-12 or xk >= 1.0 - 1e-12: continue
            dk += wt * D(xk)
            dist = {((pref << 1), (pref << 1) | 1): 1.0}
            for i in range(k + 1, K):
                contrib = 0.0
                ndist = {}
                for (a, b), prob in dist.items():
                    xi = x_cond(a, i); yi = x_cond(b, i)
                    contrib += prob * (h(max(xi, yi)) - 0.5 * (h(xi) + h(yi)))
                    p00 = 1.0 - max(xi, yi); p11 = min(xi, yi)
                    p10 = max(0.0, xi - yi); p01 = max(0.0, yi - xi)
                    if p00 > 1e-15: ndist[(a<<1, b<<1)] = ndist.get((a<<1, b<<1), 0.0) + prob * p00
                    if p11 > 1e-15: ndist[((a<<1)|1, (b<<1)|1)] = ndist.get(((a<<1)|1, (b<<1)|1), 0.0) + prob * p11
                    if p10 > 1e-15: ndist[((a<<1)|1, b<<1)] = ndist.get(((a<<1)|1, b<<1), 0.0) + prob * p10
                    if p01 > 1e-15: ndist[(a<<1, (b<<1)|1)] = ndist.get((a<<1, (b<<1)|1), 0.0) + prob * p01
                dk += wt * 2.0 * xk * (1.0 - xk) * contrib
                dist = ndist
            c_leaf = 0.0
            for (sa, sb), prob in dist.items():
                c_leaf += prob * (
                    m1 * (h(max(q1[sa], q1[sb])) - 0.5*(h1[sa]+h1[sb])) +
                    m2 * (h(max(q2[sa], q2[sb])) - 0.5*(h2[sa]+h2[sb]))
                )
            dk += wt * 2.0 * xk * (1.0 - xk) * c_leaf
        deltas.append(dk)
    deltas.append(sum(w[s] * D(q1[s]) for s in range(S)))
    deltas.append(sum(w[s] * D(q2[s]) for s in range(S)))
    return p_max, ps + [p_l1, p_l2], deltas

rng = np.random.default_rng(99)
print("=== Test 1A: K=1, G=2 leaf groups (2 branches, 2 leaf densities each!) ===", flush=True)
best_pm = 1.0; best_sol = None
for trial in range(150):
    z0 = rng.normal(0.0, 1.5, size=6)
    def loss(z):
        m1 = math.exp(np.clip(z[0], -3, 6))
        m2 = math.exp(np.clip(z[1], -3, 6))
        q1 = 1.0 / (1.0 + np.exp(-np.clip(z[2:4], -8, 8)))
        q2 = 1.0 / (1.0 + np.exp(-np.clip(z[4:6], -8, 8)))
        pm, ps, ds = eval_K_2group(1, m1, m2, q1, q2, [1, 1])
        viol = sum(max(0.0, d)**2 for d in ds)
        return pm + 300.0 * viol + 10.0 * sum(max(0.0, d) for d in ds)
    res = minimize(loss, z0, method='Nelder-Mead', options={'maxiter': 3000})
    m1 = math.exp(np.clip(res.x[0], -3, 6))
    m2 = math.exp(np.clip(res.x[1], -3, 6))
    q1 = 1.0 / (1.0 + np.exp(-np.clip(res.x[2:4], -8, 8)))
    q2 = 1.0 / (1.0 + np.exp(-np.clip(res.x[4:6], -8, 8)))
    pm, ps, ds = eval_K_2group(1, m1, m2, q1, q2, [1, 1])
    if max(ds) <= 1e-6 and pm < best_pm:
        best_pm = pm; best_sol = (pm, m1, m2, q1, q2, ps, ds)
print(f"  K=1 G=2 MIN p_max = {best_pm:.8f}", flush=True)
if best_sol:
    pm, m1, m2, q1, q2, ps, ds = best_sol
    print(f"    m=({m1:.2f},{m2:.2f}), q1={np.round(q1,4)}, q2={np.round(q2,4)}, ps={np.round(ps,5)}, ds={[round(x,6) for x in ds]}", flush=True)

print("\n=== Test 1B: K=2, G=2 leaf groups + sparse active masks ===", flush=True)
for act in [(1,1,1,1), (1,1,1,0), (1,1,0,1), (1,0,1,1)]:
    best_pm = 1.0; best_sol = None
    for trial in range(100):
        z0 = rng.normal(0.0, 1.5, size=10)
        def loss(z):
            m1 = math.exp(np.clip(z[0], -3, 6))
            m2 = math.exp(np.clip(z[1], -3, 6))
            q1 = 1.0 / (1.0 + np.exp(-np.clip(z[2:6], -8, 8)))
            q2 = 1.0 / (1.0 + np.exp(-np.clip(z[6:10], -8, 8)))
            pm, ps, ds = eval_K_2group(2, m1, m2, q1, q2, act)
            viol = sum(max(0.0, d)**2 for d in ds)
            return pm + 300.0 * viol + 10.0 * sum(max(0.0, d) for d in ds)
        res = minimize(loss, z0, method='Nelder-Mead', options={'maxiter': 3000})
        m1 = math.exp(np.clip(res.x[0], -3, 6))
        m2 = math.exp(np.clip(res.x[1], -3, 6))
        q1 = 1.0 / (1.0 + np.exp(-np.clip(res.x[2:6], -8, 8)))
        q2 = 1.0 / (1.0 + np.exp(-np.clip(res.x[6:10], -8, 8)))
        pm, ps, ds = eval_K_2group(2, m1, m2, q1, q2, act)
        if max(ds) <= 1e-6 and pm < best_pm:
            best_pm = pm; best_sol = (pm, m1, m2, q1, q2, ps, ds)
    print(f"  K=2 G=2 act={act}: MIN p_max = {best_pm:.8f}", flush=True)
    if best_sol and best_pm < 0.499:
        pm, m1, m2, q1, q2, ps, ds = best_sol
        print(f"    COUNTEREXAMPLE! m=({m1:.2f},{m2:.2f}), q1={np.round(q1,4)}, q2={np.round(q2,4)}, ps={np.round(ps,5)}, ds={[round(x,6) for x in ds]}", flush=True)
