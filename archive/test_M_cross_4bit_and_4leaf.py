import math, random, numpy as np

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

# Generate a rich, diverse pool of 4-bit UC families (especially small max_p and asymmetric ones!)
rng = random.Random(42)
fams_set = set()
# All size-2 and size-3 and random generator closures
for _ in range(8000):
    k = rng.choice([2, 3, 4, 5])
    gens = rng.sample(range(16), k)
    if rng.random() < 0.7:
        gens[0] = 0
    f = close_uc(gens)
    if 2 <= len(f) <= 15:
        fams_set.add(f)

# Score by max_p and keep the sharpest 260 families (including all with max_p <= 0.625 + diverse random)
fams_list = []
for f in fams_set:
    ps = [sum(1 for e in f if (e >> (3 - b)) & 1) / len(f) for b in range(4)]
    fams_list.append((max(ps), min(ps), len(f), f))
fams_list.sort()
# Take top 180 lowest max_p + 80 spread across all sizes
pool = [x[3] for x in fams_list[:180]]
rest = [x[3] for x in fams_list[180:]]
rng.shuffle(rest)
pool += rest[:80]
M = len(pool)
print(f"Total unique 4-bit UC generated: {len(fams_set)}, testing pool M={M}")

H_arr = np.zeros(M)
P_arr = np.zeros((M, 4))
phis_arr = np.zeros((M, 4, len(YS_NP)))
masks_arr = np.zeros((M, 16), dtype=bool)
for i, elems in enumerate(pool):
    mu = np.zeros(16)
    for e in elems:
        mu[e] = 1.0 / len(elems)
        masks_arr[i, e] = True
    H_arr[i] = math.log2(len(elems))
    for b in range(4):
        P_arr[i, b] = sum(mu[e] for e in elems if (e >> (3 - b)) & 1)
    phis_arr[i] = compute_phi_profiles(mu, 4)

M_pair = np.zeros((M, M))
for i in range(M):
    for j in range(M):
        M_pair[i, j] = eval_M_from_phi(phis_arr[i], masks_arr[j], 4)

print(f"Sanity max(M(F,F) - H(F)) = {np.max(np.diag(M_pair) - H_arr):.3e}")

# Check 2-leaf floor
best_2 = 1.0; wit_2 = None
valid_xy = []
for ix in range(M):
    for iy in range(M):
        if M_pair[ix, iy] <= min(H_arr[ix], H_arr[iy]) + 1e-8 and M_pair[iy, ix] <= min(H_arr[ix], H_arr[iy]) + 1e-8:
            valid_xy.append((ix, iy))
            px, py = P_arr[ix], P_arr[iy]
            p1s = np.linspace(0.01, 0.5, 50)
            vals = np.maximum(p1s, np.max((1.0 - p1s)[:, None] * px[None, :] + p1s[:, None] * py[None, :], axis=1))
            if vals.min() < best_2 - 1e-6:
                for p1, v in zip(p1s, vals):
                    if v < best_2 - 1e-6:
                        ht = (1.0 - p1) * H_arr[ix] + p1 * H_arr[iy]
                        pm = (1.0 - p1) * phis_arr[ix] + p1 * phis_arr[iy]
                        if eval_M_from_phi(pm, masks_arr[ix], 4) <= ht + 1e-7 and eval_M_from_phi(pm, masks_arr[iy], 4) <= ht + 1e-7:
                            best_2 = v; wit_2 = (ix, iy, p1)

print(f"4-bit UC 2-leaf M_cross: valid_xy={len(valid_xy)}/{M*M}, MIN max_p = {best_2:.6f}", flush=True)
if wit_2 and best_2 < 0.5 - 1e-5:
    ix, iy, p1 = wit_2
    print(f"  COUNTEREXAMPLE 2-LEAF! X={pool[ix]}, Y={pool[iy]}, p1={p1:.4f}", flush=True)

# Check 3-leaf floor!
best_3 = 1.0; wit_3 = None
q1_grid = np.linspace(0.1, 0.9, 9)
p1_grid = np.linspace(0.02, 0.50, 25)
# Shuffle valid_xy if huge, or check all if <= 15000
print(f"Checking 3-leaf across {len(valid_xy)} valid (X,Y) pairs...", flush=True)
for idx_xy, (ix, iy) in enumerate(valid_xy):
    hx, hy = H_arr[ix], H_arr[iy]
    px, py = P_arr[ix], P_arr[iy]
    mmax_z = np.maximum(M_pair[:, ix], M_pair[:, iy])
    hmax = max(hx, hy)
    cand_z = np.where((mmax_z <= H_arr + 1e-8) & (mmax_z <= hmax + 1e-8))[0]
    if len(cand_z) == 0: continue
    for q1 in q1_grid:
        h1 = (1.0 - q1) * hx + q1 * hy
        zs = cand_z[mmax_z[cand_z] <= h1 + 1e-8]
        if len(zs) == 0: continue
        pm = (1.0 - q1) * px + q1 * py
        pz = P_arr[zs]
        mix = (1.0 - p1_grid)[None, :, None] * pz[:, None, :] + p1_grid[None, :, None] * pm[None, None, :]
        vals = np.maximum(p1_grid[None, :], mix.max(axis=2))
        min_per_z = vals.min(axis=1)
        good_idx = np.where(min_per_z < best_3 - 1e-6)[0]
        if len(good_idx) == 0: continue
        phi_m = (1.0 - q1) * phis_arr[ix] + q1 * phis_arr[iy]
        if eval_M_from_phi(phi_m, masks_arr[ix], 4) > h1 + 1e-7: continue
        if eval_M_from_phi(phi_m, masks_arr[iy], 4) > h1 + 1e-7: continue
        for gi in good_idx:
            iz = int(zs[gi])
            if eval_M_from_phi(phi_m, masks_arr[iz], 4) <= min(H_arr[iz], h1) + 1e-7:
                for pi in np.argsort(vals[gi]):
                    v = float(vals[gi, pi])
                    if v >= best_3 - 1e-6: break
                    p1 = float(p1_grid[pi])
                    htot = (1.0 - p1) * H_arr[iz] + p1 * h1
                    phi_tot = (1.0 - p1) * phis_arr[iz] + p1 * phi_m
                    if eval_M_from_phi(phi_tot, masks_arr[iz], 4) <= htot + 1e-7 and \
                       eval_M_from_phi(phi_tot, masks_arr[ix], 4) <= htot + 1e-7 and \
                       eval_M_from_phi(phi_tot, masks_arr[iy], 4) <= htot + 1e-7:
                        best_3 = v; wit_3 = (ix, iy, iz, q1, p1)
                        print(f"  [NEW BEST 4-bit 3-leaf] {best_3:.6f} | q1={q1:.2f} p1={p1:.2f} | PX={np.round(px,3)} PY={np.round(py,3)} PZ={np.round(P_arr[iz],3)}", flush=True)
                        break

print(f"FINAL 4-bit UC 3-leaf M_cross floor: {best_3:.6f} | wit={wit_3}")
if wit_3 and best_3 < 0.5 - 1e-5:
    ix, iy, iz, q1, p1 = wit_3
    print(f"   X={pool[ix]}\n   Y={pool[iy]}\n   Z={pool[iz]}")
