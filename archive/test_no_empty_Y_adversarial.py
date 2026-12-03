import math, random, numpy as np, torch

torch.set_num_threads(4)

def h_np(x):
    x = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0, -x * np.log2(x) - (1.0 - x) * np.log2(1.0 - x))

YS_NP = np.sort(np.unique(np.concatenate([np.linspace(0.0, 1.0, 41), [1e-6, 1e-4, 1e-3, 5e-3, 0.02, 0.05]])))

def compute_phi_profiles(mu, d):
    G = len(YS_NP)
    ms = [None] * (d + 1); ms[d] = mu
    for k in range(d - 1, -1, -1):
        ms[k] = ms[k + 1].reshape(1 << k, 2).sum(axis=1)
    phis = np.zeros((d, G))
    for k in range(d):
        m2 = ms[k + 1].reshape(1 << k, 2)
        mk = ms[k]
        mask = mk > 1e-15
        q = np.zeros_like(mk)
        q[mask] = m2[mask, 1] / mk[mask]
        u = q[:, None] + YS_NP[None, :] * (1.0 - q[:, None])
        phis[k] = (mk[:, None] * h_np(u)).sum(axis=0)
    return phis

def eval_M_from_phi(phis, supp_mask, d):
    bs = [None] * (d + 1); bs[d] = supp_mask.astype(bool)
    for k in range(d - 1, -1, -1):
        bs[k] = bs[k + 1].reshape(1 << k, 2).any(axis=1)
    V = np.zeros(1 << d)
    for k in range(d - 1, -1, -1):
        V2 = V.reshape(1 << k, 2)
        b2 = bs[k + 1].reshape(1 << k, 2)
        V0, V1 = V2[:, 0], V2[:, 1]
        h0, h1 = b2[:, 0], b2[:, 1]
        phi = phis[k]
        cand = phi[None, :] + (1.0 - YS_NP)[None, :] * V0[:, None] + YS_NP[None, :] * V1[:, None]
        V_both = cand.max(axis=1)
        V_only0 = phi[0] + V0
        V_only1 = phi[-1] + V1
        V = np.where(h0 & h1, V_both, np.where(h0, V_only0, np.where(h1, V_only1, 0.0)))
    return float(V[0])

def close_uc(gens):
    s = set(gens)
    changed = True
    while changed:
        changed = False
        lst = list(s)
        for a in lst:
            for b in lst:
                u = a | b
                if u not in s:
                    s.add(u); changed = True
    return tuple(sorted(s))

# Test d=5 UC where X has 0 in X, Y has NO 0 in Y and NO forced-1 coordinate!
rng = random.Random(99)
d = 5; N = 1 << d
xs_set = set(); ys_set = set()
for _ in range(25000):
    k = rng.choice([2, 3, 4, 5, 6])
    gens = rng.sample(range(1, N), k)
    fY = close_uc(gens)
    if 2 <= len(fY) <= N - 1:
        ps = [sum(1 for e in fY if (e >> (d - 1 - b)) & 1) / len(fY) for b in range(d)]
        if max(ps) < 0.99:
            ys_set.add((max(ps), fY))
    fX = close_uc([0] + gens)
    if 2 <= len(fX) <= N - 1:
        ps = [sum(1 for e in fX if (e >> (d - 1 - b)) & 1) / len(fX) for b in range(d)]
        xs_set.add((max(ps), fX))

xs_list = [f for _, f in sorted(xs_set)[:180]]
ys_list = [f for _, f in sorted(ys_set)[:180]]
print(f"d=5 adversarial pools: |X|={len(xs_list)} (min max_p={sorted(xs_set)[0][0]:.4f}), |Y_no_empty|={len(ys_list)} (min max_p={sorted(ys_set)[0][0]:.4f})")

def prep(lst):
    M = len(lst)
    H = np.zeros(M); P = np.zeros((M, d))
    phis = np.zeros((M, d, len(YS_NP))); masks = np.zeros((M, N), dtype=bool)
    for i, elems in enumerate(lst):
        mu = np.zeros(N)
        for e in elems: mu[e] = 1.0 / len(elems); masks[i, e] = True
        H[i] = math.log2(len(elems))
        for b in range(d): P[i, b] = sum(mu[e] for e in elems if (e >> (d - 1 - b)) & 1)
        phis[i] = compute_phi_profiles(mu, d)
    return H, P, phis, masks

HX, PX, phiX, maskX = prep(xs_list)
HY, PY, phiY, maskY = prep(ys_list)

MXY = np.zeros((len(xs_list), len(ys_list)))
MYX = np.zeros((len(ys_list), len(xs_list)))
for i in range(len(xs_list)):
    for j in range(len(ys_list)):
        MXY[i, j] = eval_M_from_phi(phiX[i], maskY[j], d)
        MYX[j, i] = eval_M_from_phi(phiY[j], maskX[i], d)

ts = np.linspace(0.0, 1.0, 101)
p1s = np.linspace(0.0, 0.5, 51)
for name, fn, grid, cap_p1 in [
    ("ONLY M(X,Y)<=HX (any t)", lambda i,j: MXY[i,j] <= HX[i]+1e-8, ts, False),
    ("ONLY M(X,Y)<=min(HX,HY) (any t)", lambda i,j: MXY[i,j] <= min(HX[i],HY[j])+1e-8, ts, False),
    ("BOTH M(X,Y),M(Y,X)<=min (any t)", lambda i,j: MXY[i,j] <= min(HX[i],HY[j])+1e-8 and MYX[j,i] <= min(HX[i],HY[j])+1e-8, ts, False),
    ("ONLY M(X,Y)<=HX (p1<=0.5)", lambda i,j: MXY[i,j] <= HX[i]+1e-8, p1s, True),
    ("BOTH M(X,Y),M(Y,X)<=min (p1<=0.5)", lambda i,j: MXY[i,j] <= min(HX[i],HY[j])+1e-8 and MYX[j,i] <= min(HX[i],HY[j])+1e-8, p1s, True),
]:
    best = 1.0; wit = None; cnt = 0
    for i in range(len(xs_list)):
        for j in range(len(ys_list)):
            if not fn(i, j): continue
            cnt += 1
            vals = np.max((1.0 - grid)[:, None] * PX[i][None, :] + grid[:, None] * PY[j][None, :], axis=1)
            if cap_p1: vals = np.maximum(grid, vals)
            mv = float(vals.min())
            if mv < best - 1e-7:
                best = mv; wit = (i, j, float(grid[np.argmin(vals)]))
    print(f"  [{name:34s}] pairs={cnt:5d} | MIN max_p = {best:.6f}", flush=True)
    if wit and best < 0.5 - 1e-5:
        i, j, t = wit
        print(f"     X={xs_list[i][:8]} (|X|={len(xs_list[i])}, H={HX[i]:.3f}, P={np.round(PX[i],3)})", flush=True)
        print(f"     Y={ys_list[j][:8]} (|Y|={len(ys_list[j])}, H={HY[j]:.3f}, P={np.round(PY[j],3)}) | t={t:.3f}", flush=True)
        print(f"     M(X,Y)={MXY[i,j]:.4f}, M(Y,X)={MYX[j,i]:.4f}", flush=True)
