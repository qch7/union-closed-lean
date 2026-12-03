import math, numpy as np

def h_np(x):
    x = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0, -x * np.log2(x) - (1.0 - x) * np.log2(1.0 - x))

YS_NP = np.sort(np.unique(np.concatenate([np.linspace(0.0, 1.0, 49), [1e-6, 1e-5, 1e-4, 1e-3, 5e-3, 0.02, 0.05]])))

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

def enum_uc_3bit(min_size=2):
    fams = []
    for mask in range(1, 1 << 8):
        elems = [x for x in range(8) if (mask >> x) & 1]
        if len(elems) < min_size: continue
        ok = True
        for a in elems:
            for b in elems:
                if not ((mask >> (a | b)) & 1):
                    ok = False; break
            if not ok: break
        if ok:
            fams.append(elems)
    return fams

fams3 = enum_uc_3bit(min_size=1)
M = len(fams3)
H_arr = np.zeros(M)
P_arr = np.zeros((M, 3))
phis_arr = np.zeros((M, 3, len(YS_NP)))
masks_arr = np.zeros((M, 8), dtype=bool)
for i, elems in enumerate(fams3):
    mu = np.zeros(8)
    for e in elems:
        mu[e] = 1.0 / len(elems)
        masks_arr[i, e] = True
    H_arr[i] = math.log2(len(elems))
    for b in range(3):
        P_arr[i, b] = sum(mu[e] for e in elems if (e >> (2 - b)) & 1)
    phis_arr[i] = compute_phi_profiles(mu, 3)

M_pair = np.zeros((M, M))
for i in range(M):
    for j in range(M):
        M_pair[i, j] = eval_M_from_phi(phis_arr[i], masks_arr[j], 3)

# IMPORTANT: If H_X == H_Y == 0 (both size 1), then at K->inf H(mu_0)=H(mu_1)=0,
# so root M_self <= H requires p1 >= 0.5!
# If at least one of X, Y has H > 0, then p1 can be any in (0, 1).
# Wait: what if H_X == 0 and H_Y == 0? Then root has p1 >= 0.5, so max_p >= 0.5!
# So we only need to check pairs/triples where total entropy > 0 (i.e. at least one leaf has H > 0).
# AND NOTE: for 2-leaf (1-p1) d_0 x X^K + p1 d_1 x Y^K:
#   Wait: if p1 = 0, it's just X^K (which is UC so max_p >= 0.5)!
#   If p1 > 0, we require M(X, Y) <= min(H_X, H_Y) AND M(Y, X) <= min(H_X, H_Y)!
#   Wait: CHECK! At K->inf, M(X^K, supp(Y)^K) <= H(Y^K) AND <= H(X^K) + log2(p1/(1-p1)),
#   so M(X, Y) <= min(H_X, H_Y) AND M(Y, X) <= min(H_X, H_Y) AND M_self(mu) <= H(mu):
#   M_self(mu) = max( M((1-p1)X + p1 Y, supp(X)), M((1-p1)X + p1 Y, supp(Y)) ) <= (1-p1)H_X + p1 H_Y!

best_2 = 1.0; wit_2 = None
valid_xy = []
for ix in range(M):
    for iy in range(M):
        if H_arr[ix] == 0 and H_arr[iy] == 0: continue
        if M_pair[ix, iy] <= min(H_arr[ix], H_arr[iy]) + 1e-8 and M_pair[iy, ix] <= min(H_arr[ix], H_arr[iy]) + 1e-8:
            valid_xy.append((ix, iy))
            # Check 2-leaf min max_p over p1 in (0, 0.5]
            px, py = P_arr[ix], P_arr[iy]
            # Quick lower bound on max(p1, max((1-p1)px + p1 py)):
            p1s = np.linspace(0.01, 0.5, 50)
            vals = np.maximum(p1s, np.max((1.0 - p1s)[:, None] * px[None, :] + p1s[:, None] * py[None, :], axis=1))
            if vals.min() < best_2 - 1e-6:
                for p1, v in zip(p1s, vals):
                    if v < best_2 - 1e-6:
                        h_tot = (1.0 - p1) * H_arr[ix] + p1 * H_arr[iy]
                        phi_m = (1.0 - p1) * phis_arr[ix] + p1 * phis_arr[iy]
                        if eval_M_from_phi(phi_m, masks_arr[ix], 3) <= h_tot + 1e-7 and \
                           eval_M_from_phi(phi_m, masks_arr[iy], 3) <= h_tot + 1e-7:
                            best_2 = v; wit_2 = (ix, iy, p1)

print(f"Valid non-trivial (X, Y) pairs: {len(valid_xy)}")
print(f"2-leaf tensor-power M_cross floor (3-bit UC): {best_2:.6f} | wit={wit_2}")
if wit_2:
    ix, iy, p1 = wit_2
    print(f"   X={fams3[ix]}, Y={fams3[iy]}, p1={p1:.4f}, PX={np.round(P_arr[ix],4)}, PY={np.round(P_arr[iy],4)}")

# Fast 3-leaf check!
# Note: in 3-leaf, either H_X > 0 or H_Y > 0 or H_Z > 0.
# First include ALL pairs (ix, iy) where M(X,Y) <= min(H_X,H_Y) and M(Y,X) <= min(H_X,H_Y) (even both H=0 if H_Z>0).
all_xy = []
for ix in range(M):
    for iy in range(M):
        if M_pair[ix, iy] <= min(H_arr[ix], H_arr[iy]) + 1e-8 and M_pair[iy, ix] <= min(H_arr[ix], H_arr[iy]) + 1e-8:
            all_xy.append((ix, iy))

best_3 = 1.0; wit_3 = None
q1_grid = np.linspace(0.05, 0.95, 19)
p1_grid = np.linspace(0.01, 0.50, 50)

# Pre-filter: for each (ix, iy), if both H_X=H_Y=0, q1 must be >= 0.5
for ix, iy in all_xy:
    hx, hy = H_arr[ix], H_arr[iy]
    px, py = P_arr[ix], P_arr[iy]
    mmax_z = np.maximum(M_pair[:, ix], M_pair[:, iy])
    hmax = max(hx, hy)
    cand_z = np.where((mmax_z <= H_arr + 1e-8) & (mmax_z <= hmax + 1e-8))[0]
    if len(cand_z) == 0: continue
    for q1 in q1_grid:
        if hx == 0 and hy == 0 and q1 < 0.5: continue
        h1 = (1.0 - q1) * hx + q1 * hy
        zs = cand_z[mmax_z[cand_z] <= h1 + 1e-8]
        if len(zs) == 0: continue
        pm = (1.0 - q1) * px + q1 * py
        # Vectorized min over zs and p1_grid!
        # P_arr[zs]: (Z, 3), p1_grid: (P,)
        # mix: (Z, P, 3)
        pz = P_arr[zs]
        mix = (1.0 - p1_grid)[None, :, None] * pz[:, None, :] + p1_grid[None, :, None] * pm[None, None, :]
        vals = np.maximum(p1_grid[None, :], mix.max(axis=2)) # (Z, P)
        min_per_z = vals.min(axis=1)
        good_idx = np.where(min_per_z < best_3 - 1e-6)[0]
        if len(good_idx) == 0: continue
        # Check M_self(mu_1) <= h1 only when promising!
        phi_m = (1.0 - q1) * phis_arr[ix] + q1 * phis_arr[iy]
        if hx > 0 or hy > 0:
            if eval_M_from_phi(phi_m, masks_arr[ix], 3) > h1 + 1e-7: continue
            if eval_M_from_phi(phi_m, masks_arr[iy], 3) > h1 + 1e-7: continue
        for gi in good_idx:
            iz = int(zs[gi])
            if hx == 0 and hy == 0 and H_arr[iz] == 0: continue
            if eval_M_from_phi(phi_m, masks_arr[iz], 3) <= min(H_arr[iz], h1) + 1e-7:
                # Also check root M_self(mu) <= H(mu) at the best p1!
                for pi in np.argsort(vals[gi]):
                    v = float(vals[gi, pi])
                    if v >= best_3 - 1e-6: break
                    p1 = float(p1_grid[pi])
                    htot = (1.0 - p1) * H_arr[iz] + p1 * h1
                    phi_tot = (1.0 - p1) * phis_arr[iz] + p1 * phi_m
                    if eval_M_from_phi(phi_tot, masks_arr[iz], 3) <= htot + 1e-7 and \
                       eval_M_from_phi(phi_tot, masks_arr[ix], 3) <= htot + 1e-7 and \
                       eval_M_from_phi(phi_tot, masks_arr[iy], 3) <= htot + 1e-7:
                        best_3 = v; wit_3 = (ix, iy, iz, q1, p1)
                        print(f"  [NEW BEST 3-leaf] {best_3:.6f} | X={fams3[ix]} Y={fams3[iy]} Z={fams3[iz]} q1={q1:.2f} p1={p1:.2f}", flush=True)
                        break

print(f"FINAL 3-leaf tensor-power M_cross floor (3-bit UC): {best_3:.6f} | wit={wit_3}")
