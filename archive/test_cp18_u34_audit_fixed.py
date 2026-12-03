import math
import numpy as np

def h(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

def compute_deltas_and_thm35(F, n, perm):
    # Remap bits of each s in F according to perm: bit k of remapped s is bit perm[k] of s
    F_p = []
    for s in F:
        ns = 0
        for k, orig in enumerate(perm):
            if (s >> orig) & 1:
                ns |= (1 << k)
        F_p.append(ns)
    N = len(F_p)
    by_pref = [{} for _ in range(n + 1)]
    for s in F_p:
        for L in range(n + 1):
            pref = s & ((1 << L) - 1)
            by_pref[L][pref] = by_pref[L].get(pref, 0) + 1
    def x_cond(pref, L):
        tot = by_pref[L].get(pref, 0)
        if tot == 0: return 0.0
        return by_pref[L + 1].get(pref | (1 << L), 0) / tot

    deltas = []
    thm35_max = -1e9
    thm35_opt = -1e9
    for k in range(n):
        dk = 0.0
        for pref, tot in by_pref[k].items():
            xk = x_cond(pref, k)
            if xk <= 0.0 or xk >= 1.0:
                continue
            w = tot / N
            dist = {(pref, pref | (1 << k)): 1.0}
            inner_max = 0.0
            inner_opt = 0.0
            for i in range(k + 1, n):
                ndist = {}
                bit = 1 << i
                for (a, b), prob in dist.items():
                    xi = x_cond(a, i)
                    yi = x_cond(b, i)
                    rmax = max(xi, yi)
                    ropt = max(rmax, min(0.5, min(1.0, xi + yi)))
                    inner_max += prob * (h(rmax) - h(yi))
                    inner_opt += prob * (h(ropt) - h(yi))
                    if i < n - 1:
                        p00 = 1.0 - rmax
                        p11 = min(xi, yi)
                        p10 = max(0.0, xi - yi)
                        p01 = max(0.0, yi - xi)
                        if p00 > 0: ndist[(a, b)] = ndist.get((a, b), 0.0) + prob * p00
                        if p11 > 0: ndist[(a | bit, b | bit)] = ndist.get((a | bit, b | bit), 0.0) + prob * p11
                        if p10 > 0: ndist[(a | bit, b)] = ndist.get((a | bit, b), 0.0) + prob * p10
                        if p01 > 0: ndist[(a, b | bit)] = ndist.get((a, b | bit), 0.0) + prob * p01
                dist = ndist
            dk += w * 2.0 * xk * (1.0 - xk) * inner_max
            if inner_max > thm35_max: thm35_max = inner_max
            if inner_opt > thm35_opt: thm35_opt = inner_opt
        deltas.append(dk)
    return deltas, thm35_max, thm35_opt

# Replicate exact CP17 SA at n=6 to collect 5 distinct U34 counterexamples and audit under pi_rev & Thm35!
rng = np.random.default_rng(123)
n = 6
M = 1 << n
id_perm = list(range(n))
rev_perm = list(range(n - 1, -1, -1))
found = []
for r in range(60):
    sz = int(rng.integers(5, 45))
    F_set = set(int(x) for x in rng.choice(M, size=sz, replace=False))
    def eval_set(Fs):
        Fl = list(Fs)
        L = len(Fl)
        pm = max(sum(1 for s in Fl if (s >> i) & 1) / L for i in range(n))
        ds, _, _ = compute_deltas_and_thm35(Fl, n, id_perm)
        viol = sum(max(0.0, d) for d in ds)
        return pm, viol, ds
    def energy(pm_v, viol_v):
        return max(0.0, pm_v - 0.46) * 2.0 + viol_v * 5.0 + (0.0 if pm_v < 0.5 else 0.5)
    pm, viol, ds = eval_set(F_set)
    cur_e = energy(pm, viol)
    for step in range(2000):
        T = 0.05 * ((0.0005 / 0.05) ** (step / 2000))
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
        if pm < 0.5 - 1e-12 and viol <= 1e-12:
            Fl = sorted(F_set)
            ds_f, t35_f, t35o_f = compute_deltas_and_thm35(Fl, n, id_perm)
            ds_r, t35_r, t35o_r = compute_deltas_and_thm35(Fl, n, rev_perm)
            found.append((len(Fl), pm, max(ds_f), max(ds_r), t35_f, t35o_f, t35_r, t35o_r))
            print(f"  U34 CE #{len(found)}: |F|={len(Fl)}, pmax={pm:.5f} | max(D_fwd)={max(ds_f):+.5f} | max(D_rev)={max(ds_r):+.5f} | Thm35_fwd={t35_f:+.4f} (OPT={t35o_f:+.4f}) | Thm35_rev={t35_r:+.4f} (OPT={t35o_r:+.4f})", flush=True)
            break
    if len(found) >= 5:
        break
print(f"Total n=6 U34 counterexamples audited: {len(found)}", flush=True)
