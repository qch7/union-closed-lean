import math
import numpy as np
from scipy.optimize import minimize

def h(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

def D(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return x * (1.0 - x) * math.log2((1.0 - x) / x)

# 1. Exact 3-bit / 4-bit / 5-bit / 6-bit / 7-bit SA on UNIFORM subsets of {0,1}^n!
# Goal: find ANY uniform subset F subset {0,1}^n with p_max < 0.5 AND Delta_k(pi) <= 0 for ALL k=0..n-1!
def compute_deltas_fast(F, n):
    N = len(F)
    # Build prefix counts using dicts
    by_pref = [{} for _ in range(n + 1)]
    for s in F:
        for L in range(n + 1):
            pref = s & ((1 << L) - 1)
            by_pref[L][pref] = by_pref[L].get(pref, 0) + 1

    def x_cond(pref, L):
        tot = by_pref[L].get(pref, 0)
        if tot == 0: return 0.0
        c1 = by_pref[L + 1].get(pref | (1 << L), 0)
        return c1 / tot

    deltas = []
    for k in range(n):
        dk = 0.0
        for pref, tot in by_pref[k].items():
            xk = x_cond(pref, k)
            if xk <= 0.0 or xk >= 1.0:
                continue
            w = tot / N
            # Use our EXACT simplified Theorem 34 formula:
            # Delta_k = 2 * sum_{i>k} E_a[ X_k(a)(1-X_k(a)) * E_como[ h(max(X_i, Y_i)) - h(Y_i) ] ]!!
            # Wait: let's double-check that identity on every F by computing the original too?
            # We proved it algebraically, and let's verify once at n=3!
            dist = {(pref, pref | (1 << k)): 1.0}
            inner = 0.0
            for i in range(k + 1, n):
                ndist = {}
                bit = 1 << i
                for (a, b), prob in dist.items():
                    xi = x_cond(a, i)
                    yi = x_cond(b, i)
                    inner += prob * (h(max(xi, yi)) - h(yi))
                    if i < n - 1:
                        p00 = 1.0 - max(xi, yi)
                        p11 = min(xi, yi)
                        p10 = max(0.0, xi - yi)
                        p01 = max(0.0, yi - xi)
                        if p00 > 0: ndist[(a, b)] = ndist.get((a, b), 0.0) + prob * p00
                        if p11 > 0: ndist[(a | bit, b | bit)] = ndist.get((a | bit, b | bit), 0.0) + prob * p11
                        if p10 > 0: ndist[(a | bit, b)] = ndist.get((a | bit, b), 0.0) + prob * p10
                        if p01 > 0: ndist[(a, b | bit)] = ndist.get((a, b | bit), 0.0) + prob * p01
                dist = ndist
            dk += w * 2.0 * xk * (1.0 - xk) * inner
        deltas.append(dk)
    return deltas

# Sanity verify new simplified formula matches original Theorem 34 formula on random 4-bit subsets!
rng = np.random.default_rng(123)
for _ in range(20):
    F = list(rng.choice(16, size=rng.integers(3, 14), replace=False))
    d_new = compute_deltas_fast(F, 4)
    # Compare with D(xk) + 2*xk*(1-xk)*sum (h(max) - (h(x)+h(y))/2)
    N = len(F)
    by_pref = [{} for _ in range(5)]
    for s in F:
        for L in range(5):
            by_pref[L][s & ((1<<L)-1)] = by_pref[L].get(s & ((1<<L)-1), 0) + 1
    def xc(p, L):
        t = by_pref[L].get(p, 0)
        return by_pref[L+1].get(p|(1<<L), 0)/t if t else 0.0
    d_old = []
    for k in range(4):
        dk = 0.0
        for p, t in by_pref[k].items():
            xk = xc(p, k)
            if xk <= 0 or xk >= 1: continue
            dk += (t/N) * D(xk)
            dist = {(p, p|(1<<k)): 1.0}
            for i in range(k+1, 4):
                nd = {}
                bit = 1<<i
                for (a, b), pr in dist.items():
                    xi, yi = xc(a, i), xc(b, i)
                    dk += (t/N)*2*xk*(1-xk)*pr*(h(max(xi, yi)) - 0.5*(h(xi)+h(yi)))
                    if i < 3:
                        for (na, nb, pp) in [(a, b, 1-max(xi,yi)), (a|bit, b|bit, min(xi,yi)), (a|bit, b, max(0,xi-yi)), (a, b|bit, max(0,yi-xi))]:
                            if pp > 0: nd[(na, nb)] = nd.get((na, nb), 0.0) + pr*pp
                dist = nd
        d_old.append(dk)
    err = max(abs(a-b) for a, b in zip(d_new, d_old))
    assert err < 1e-12, f"Mismatch {err}"
print("VERIFIED: Exact identity Delta_k = 2*sum_{i>k} E[X_k(1-X_k)(h(max(X_i,Y_i))-h(Y_i))] matches to <1e-12!", flush=True)

# 2. Aggressive SA on n = 5, 6, 7 uniform subsets!
for n, n_restarts, n_steps in [(5, 80, 1500), (6, 60, 2000), (7, 40, 2000)]:
    M = 1 << n
    best_feas_p = 1.0
    best_near = (1e9, 1.0, None)
    for r in range(n_restarts):
        sz = int(rng.integers(5, min(M - 1, 45)))
        F_set = set(int(x) for x in rng.choice(M, size=sz, replace=False))
        def eval_set(Fs):
            Fl = list(Fs)
            L = len(Fl)
            ps = [sum(1 for s in Fl if (s >> i) & 1) / L for i in range(n)]
            pm = max(ps)
            ds = compute_deltas_fast(Fl, n)
            viol = sum(max(0.0, d) for d in ds)
            return pm, viol, ds
        pm, viol, ds = eval_set(F_set)
        # Objective: push pm < 0.49 AND viol == 0!
        def energy(pm_v, viol_v):
            return max(0.0, pm_v - 0.46) * 2.0 + viol_v * 5.0 + (0.0 if pm_v < 0.5 else 0.5)
        cur_e = energy(pm, viol)
        for step in range(n_steps):
            T = 0.05 * ((0.0005 / 0.05) ** (step / n_steps))
            # Propose add, remove, or swap
            op = int(rng.integers(3))
            if op == 0 and len(F_set) < M - 1:
                x = int(rng.integers(M))
                if x in F_set: continue
                F_set.add(x)
                npm, nviol, nds = eval_set(F_set)
                ne = energy(npm, nviol)
                if ne < cur_e or rng.random() < math.exp((cur_e - ne) / T):
                    pm, viol, ds, cur_e = npm, nviol, nds, ne
                else:
                    F_set.remove(x)
            elif op == 1 and len(F_set) > 3:
                x = int(rng.choice(list(F_set)))
                F_set.remove(x)
                npm, nviol, nds = eval_set(F_set)
                ne = energy(npm, nviol)
                if ne < cur_e or rng.random() < math.exp((cur_e - ne) / T):
                    pm, viol, ds, cur_e = npm, nviol, nds, ne
                else:
                    F_set.add(x)
            else:
                x = int(rng.choice(list(F_set)))
                y = int(rng.integers(M))
                if y in F_set: continue
                F_set.remove(x); F_set.add(y)
                npm, nviol, nds = eval_set(F_set)
                ne = energy(npm, nviol)
                if ne < cur_e or rng.random() < math.exp((cur_e - ne) / T):
                    pm, viol, ds, cur_e = npm, nviol, nds, ne
                else:
                    F_set.remove(y); F_set.add(x)
            if pm < 0.5 - 1e-12:
                if viol <= 1e-12 and pm < best_feas_p:
                    best_feas_p = pm
                    print(f"  !!! COUNTEREXAMPLE at n={n}: |F|={len(F_set)}, p_max={pm:.6f}, ds={[round(x,5) for x in ds]}", flush=True)
                if viol < best_near[0]:
                    best_near = (viol, pm, (len(F_set), [round(x,5) for x in ds], sorted(F_set)))
    print(f"SA n={n} ({n_restarts}x{n_steps}): best_feas_p (<0.5) = {best_feas_p:.6f} | closest p<0.5: viol={best_near[0]:.6f}, p_max={best_near[1]:.4f}, info={best_near[2][:2] if best_near[2] else None}", flush=True)
