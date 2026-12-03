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

def enum_uc_3bit():
    fams = []
    for mask in range(1, 1 << 8):
        elems = [x for x in range(8) if (mask >> x) & 1]
        if len(elems) < 2: continue
        ok = True
        for a in elems:
            for b in elems:
                if not ((mask >> (a | b)) & 1):
                    ok = False; break
            if not ok: break
        if ok: fams.append(elems)
    return fams

fams3 = enum_uc_3bit()
M = len(fams3)
H_arr = np.zeros(M); P_arr = np.zeros((M, 3))
phis_arr = np.zeros((M, 3, len(YS_NP))); masks_arr = np.zeros((M, 8), dtype=bool)
for i, elems in enumerate(fams3):
    mu = np.zeros(8)
    for e in elems: mu[e] = 1.0 / len(elems); masks_arr[i, e] = True
    H_arr[i] = math.log2(len(elems))
    for b in range(3): P_arr[i, b] = sum(mu[e] for e in elems if (e >> (2 - b)) & 1)
    phis_arr[i] = compute_phi_profiles(mu, 3)

M_pair = np.zeros((M, M))
for i in range(M):
    for j in range(M):
        M_pair[i, j] = eval_M_from_phi(phis_arr[i], masks_arr[j], 3)

ts = np.linspace(0.0, 1.0, 201)

def check_cond(name, cond_fn):
    best = 1.0; wit = None; cnt = 0
    for ix in range(M):
        for iy in range(M):
            if not cond_fn(ix, iy): continue
            cnt += 1
            vals = np.max((1.0 - ts)[:, None] * P_arr[ix][None, :] + ts[:, None] * P_arr[iy][None, :], axis=1)
            mv = float(vals.min())
            if mv < best - 1e-7:
                best = mv; wit = (ix, iy, float(ts[np.argmin(vals)]))
    print(f"[3-bit UC, ANY t in [0,1]] {name:38s}: pairs={cnt:5d}, MIN max_p = {best:.6f}", flush=True)
    if wit and best < 0.5 - 1e-5:
        ix, iy, t = wit
        print(f"   X={fams3[ix]} (H={H_arr[ix]:.3f}, P={np.round(P_arr[ix],3)}) | Y={fams3[iy]} (H={H_arr[iy]:.3f}, P={np.round(P_arr[iy],3)}) | t={t:.3f}", flush=True)
        print(f"   M(X,Y)={M_pair[ix,iy]:.4f}, M(Y,X)={M_pair[iy,ix]:.4f}", flush=True)

check_cond("M(X,Y)<=min & M(Y,X)<=min", lambda i,j: M_pair[i,j] <= min(H_arr[i],H_arr[j])+1e-8 and M_pair[j,i] <= min(H_arr[i],H_arr[j])+1e-8)
check_cond("M(X,Y)<=HY & M(Y,X)<=HY (no B!)", lambda i,j: M_pair[i,j] <= H_arr[j]+1e-8 and M_pair[j,i] <= H_arr[j]+1e-8)
check_cond("ONLY M(X,Y)<=min(HX,HY)", lambda i,j: M_pair[i,j] <= min(H_arr[i],H_arr[j])+1e-8)
check_cond("ONLY M(X,Y)<=HY (pure M-A)", lambda i,j: M_pair[i,j] <= H_arr[j]+1e-8)
check_cond("ONLY M(Y,X)<=HY (pure M-A')", lambda i,j: M_pair[j,i] <= H_arr[j]+1e-8)

# WAIT: Check if (X, Y) with M(X,Y)<=HY and M(Y,X)<=HY + p1<=0.5 can give < 0.5!
best_noB = 1.0; wit_noB = None
p1s = np.linspace(0.0, 0.5, 101)
for ix in range(M):
    for iy in range(M):
        if M_pair[ix,iy] <= H_arr[iy]+1e-8 and M_pair[iy,ix] <= H_arr[iy]+1e-8:
            vals = np.maximum(p1s, np.max((1.0 - p1s)[:, None] * P_arr[ix][None, :] + p1s[:, None] * P_arr[iy][None, :], axis=1))
            mv = float(vals.min())
            if mv < best_noB - 1e-7:
                best_noB = mv; wit_noB = (ix, iy, float(p1s[np.argmin(vals)]))
print(f"[3-bit UC, p1<=0.5, NO B: M(X,Y),M(Y,X)<=HY] MIN max_p = {best_noB:.6f}")
if wit_noB and best_noB < 0.5 - 1e-5:
    ix, iy, p1 = wit_noB
    print(f"   X={fams3[ix]} (H={H_arr[ix]:.3f}, P={np.round(P_arr[ix],3)}) | Y={fams3[iy]} (H={H_arr[iy]:.3f}, P={np.round(P_arr[iy],3)}) | p1={p1:.3f}")

# Check 4-leaf balanced tree ((X, Y), (Z, W)) with M_cross!
# Suppose H(X)=H(Y)=H(Z)=H(W) OR general H:
# Wait: for ((X, Y), (Z, W)), let mu0 = (1-q0)X + q0 Y, mu1 = (1-q1)Z + q1 W.
# At root:
#   M(mu0, supp(mu1)) = max(M(mu0, Z), M(mu0, W)) <= min(H0, H1)
#   M(mu1, supp(mu0)) = max(M(mu1, X), M(mu1, Y)) <= min(H0, H1)
# Wait: look at pairs (ix, iy) that have M(X,Y)<=min & M(Y,X)<=min.
# Can a 3-bit UC pair (X,Y) have M((1-q)X+qY, Z) <= H while M(X,Z) > H? Let's check!
valid_pairs = [(i, j) for i in range(M) for j in range(M)
               if M_pair[i,j] <= min(H_arr[i],H_arr[j])+1e-8 and M_pair[j,i] <= min(H_arr[i],H_arr[j])+1e-8]
print(f"Checking 4-leaf balanced trees from {len(valid_pairs)} valid 3-bit pairs (sampled 40000 pair-of-pairs)...")
rng = random.Random(7)
best_4 = 1.0; wit_4 = None
# Precompute 300 distinct mixtures mu = (1-q)X + qY with low max_p or diverse P!
mixes = []
for ix, iy in valid_pairs:
    for q in [0.25, 0.5, 0.75]:
        h = (1-q)*H_arr[ix] + q*H_arr[iy]
        p = (1-q)*P_arr[ix] + q*P_arr[iy]
        if p.max() < 0.62:
            phi = (1-q)*phis_arr[ix] + q*phis_arr[iy]
            if eval_M_from_phi(phi, masks_arr[ix], 3) <= h + 1e-7 and eval_M_from_phi(phi, masks_arr[iy], 3) <= h + 1e-7:
                mixes.append((ix, iy, q, h, p, phi))
print(f"Generated {len(mixes)} valid 2-leaf mixtures with max_p < 0.62")
# Sample or take diverse subset of 400 mixes
rng.shuffle(mixes)
mixes = mixes[:350]
for a in range(len(mixes)):
    ix, iy, q0, h0, p0, phi0 = mixes[a]
    for b in range(len(mixes)):
        iz, iw, q1, h1, p1m, phi1 = mixes[b]
        # Quick check if min_{t in [0,1]} max((1-t)p0 + t p1m) < best_4
        vals = np.max((1.0 - ts)[:, None] * p0[None, :] + ts[:, None] * p1m[None, :], axis=1)
        mv = float(vals.min())
        if mv >= best_4 - 1e-6: continue
        hmin = min(h0, h1)
        if eval_M_from_phi(phi0, masks_arr[iz], 3) <= hmin + 1e-7 and \
           eval_M_from_phi(phi0, masks_arr[iw], 3) <= hmin + 1e-7 and \
           eval_M_from_phi(phi1, masks_arr[ix], 3) <= hmin + 1e-7 and \
           eval_M_from_phi(phi1, masks_arr[iy], 3) <= hmin + 1e-7:
            best_4 = mv; wit_4 = (a, b, float(ts[np.argmin(vals)]))
            print(f"  [NEW BEST 4-leaf ANY t!] {best_4:.6f} | t={wit_4[2]:.3f} | p0={np.round(p0,3)} p1={np.round(p1m,3)}", flush=True)
print(f"FINAL 4-leaf balanced (ANY t in [0,1]) MIN max_p = {best_4:.6f}")
