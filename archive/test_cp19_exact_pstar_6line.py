import numpy as np
from scipy.optimize import minimize

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

c42 = 0.382885259
th42 = 0.10604564474

# Vectorized 3-atom exact adversarial PSD J solver
U = np.array([[1/np.sqrt(2), 1/np.sqrt(6)],
              [-1/np.sqrt(2), 1/np.sqrt(6)],
              [0.0, -2/np.sqrt(6)]])
Bs = []
for l1 in [0.0, 0.5, 1.0]:
    for l2 in [0.0, 0.5, 1.0]:
        for phi in np.linspace(0, np.pi, 13):
            c, s = np.cos(phi), np.sin(phi)
            Bs.append([[c*c*l1 + s*s*l2, c*s*(l1-l2)], [c*s*(l1-l2), s*s*l1 + c*c*l2]])
Bs = np.array(Bs)

def valid_Js(ws):
    W0 = ws[:, None] * ws[None, :]
    Wd = np.diag(ws)
    A = U.T @ (Wd - W0) @ U
    evals, evecs = np.linalg.eigh(A)
    evals = np.maximum(evals, 0.0)
    UA = U @ (evecs @ np.diag(np.sqrt(evals)) @ evecs.T)
    Js = W0[None, :, :] + np.einsum('ia,mab,jb->mij', UA, Bs, UA)
    return Js[np.min(Js, axis=(1, 2)) >= -1e-9]

def eval_L(xs, ws, lam, th):
    hx = h(xs); H = float(np.sum(ws * hx))
    W0 = ws[:, None] * ws[None, :]
    X = xs[:, None]; Y = xs[None, :]
    ux = X + Y - X*Y; mx = np.maximum(X, Y)
    E0 = float(np.sum(W0 * h(ux))) - H
    if lam >= 1.0 - 1e-12:
        return E0, H
    Js = valid_Js(ws)
    R = h(th * mx + (1.0 - th) * ux)
    Eth = float(np.min(np.einsum('mij,ij->m', Js, R))) - H
    return lam * E0 + (1.0 - lam) * Eth, H

# Compute exact (L_floor, c_stab) AND ALSO check the exact H_cap convex penalty!
# Notice: for ANY convex penalty g(H) = c_hi * (H - H_cap)_+, at H = h(p_lim) = 0.9604, mu = delta_{p_lim} has
#   L(delta_p) = +0.00086 (for lam=0.822) — so we CANNOT put a huge c_hi at H_cap=0.85, ONLY at H_cap ~ 0.90?
# WAIT A SECOND!! Check L(mu) at H = 0.85, 0.90, 0.95, 0.96 for lam=0.822, th=0.106!
p_test = 0.38320
print(f"=== Check L(mu) at high H for lam=0.822, th=0.10605, p={p_test} ===", flush=True)
for x in [0.30, 0.34, 0.36, 0.3832]:
    w = (1.0 - p_test) / (1.0 - x)
    v, H = eval_L(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), 0.822, th42)
    print(f"  2-atom x={x:.4f} (w={w:.4f}): H={H:.4f}, L={v:+.6f}, L/H={v/H:+.6f}")

# NOW: What is the EXACT all-n p* of the 6-Line Linear Stability Theorem?!
# Let's binary-search p* for several (lam, th, t0, delta) using exact fast evaluation!
def get_Lfloor_cstab_gam(lam, th, t0, delta, p_lim):
    # 1. Exact L_floor (2-atom scan + 1-eps corner + 3-atom starts)
    fl_corner = lam * (1.0 - 2.0 * p_lim) - (1.0 - lam)
    fl = fl_corner
    for x in np.linspace(0.22, p_lim, 120):
        w = (1.0 - p_lim) / (1.0 - x)
        v, H = eval_L(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), lam, th)
        if v / H < fl: fl = v / H
    rng = np.random.default_rng(1)
    for tr in range(8):
        x0 = np.array([0.0, 0.2965, 1.0]) if tr == 0 else np.sort(rng.uniform(0, 1, 3))
        if tr % 2 == 1: x0[2] = 1.0
        w0 = np.array([0.05, 0.83, 0.12]) if tr == 0 else rng.dirichlet([1.0, 1.0, 1.0])
        z0 = np.concatenate([x0, np.log(w0 + 1e-6)])
        res = minimize(lambda z: (lambda xs, ws: (lambda p, vH: (vH[0]/vH[1] if vH[1]>1e-5 else 10.0) + 100.0*max(0, p-p_lim))(float(np.sum(ws*xs)), eval_L(xs, ws, lam, th)))(np.clip(z[:3],0,1), np.exp(z[3:]-np.max(z[3:]))/np.sum(np.exp(z[3:]-np.max(z[3:])))), z0, method='Nelder-Mead', options={'maxiter': 400})
        xs = np.clip(res.x[:3], 0, 1); ws = np.exp(res.x[3:]-np.max(res.x[3:])); ws /= ws.sum()
        p = float(np.sum(ws*xs)); v, H = eval_L(xs, ws, lam, th)
        if p <= p_lim + 1e-5 and H > 1e-5 and v/H < fl: fl = v/H
    L_fl = -fl + 1e-6

    # 2. Exact c_stab (1-eps corner + delta_p + 2-atom scan + 3-atom starts)
    cs = (fl_corner + L_fl) / (1.0 - t0)
    # Check 2-atom x in (t0, p_lim]
    for x in np.linspace(t0 + 0.002, p_lim, 120):
        w = (1.0 - p_lim) / (1.0 - x)
        v, H = eval_L(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), lam, th)
        wt = w * (x - t0) * float(h(x))
        if wt > 1e-8 and (v + L_fl * H) / wt < cs:
            cs = (v + L_fl * H) / wt
    # Check 3-atom starts (Moffat + z)
    for tr in range(14):
        if tr == 0: x0 = np.array([0.2965, 0.383, 1.0]); w0 = np.array([0.75, 0.13, 0.12])
        elif tr == 1: x0 = np.array([0.2965, t0 + 0.015, 1.0]); w0 = np.array([0.75, 0.15, 0.10])
        elif tr == 2: x0 = np.array([0.0, p_lim, 1.0]); w0 = np.array([0.01, 0.98, 0.01])
        else:
            x0 = np.sort(rng.uniform(0, 1, 3))
            if tr % 2 == 0: x0[2] = 1.0
            w0 = rng.dirichlet([1.0, 1.0, 1.0])
        z0 = np.concatenate([x0, np.log(w0 + 1e-6)])
        def obj_cs(z):
            xs = np.clip(z[:3], 0, 1); ws = np.exp(z[3:]-np.max(z[3:])); ws /= ws.sum()
            p = float(np.sum(ws*xs)); v, H = eval_L(xs, ws, lam, th)
            wt = float(np.sum(ws * np.maximum(0.0, xs - t0) * h(xs)))
            if wt < 1e-5: return 10.0
            return (v + L_fl * H) / wt + 100.0 * max(0.0, p - p_lim)
        res = minimize(obj_cs, z0, method='Nelder-Mead', options={'maxiter': 500})
        xs = np.clip(res.x[:3], 0, 1); ws = np.exp(res.x[3:]-np.max(res.x[3:])); ws /= ws.sum()
        p = float(np.sum(ws*xs)); v, H = eval_L(xs, ws, lam, th)
        wt = float(np.sum(ws * np.maximum(0.0, xs - t0) * h(xs)))
        if p <= p_lim + 1e-5 and wt > 1e-5 and (v + L_fl * H) / wt < cs:
            cs = (v + L_fl * H) / wt

    # 3. Exact gamma_tail (1-eps corner + 2-atom scan H <= delta)
    gt = fl_corner
    for x in np.linspace(1e-4, 0.35, 200):
        w = (1.0 - p_lim) / (1.0 - x)
        H = w * float(h(x))
        if 1e-5 < H <= delta:
            v, _ = eval_L(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), lam, th)
            if v / H < gt: gt = v / H
    return L_fl, cs, gt

def min_1d_cliff(L_fl, cs, t0, delta, gt, p_lim, M=80):
    if gt <= 0 or cs <= 0: return -1.0
    d_t = c42 - t0
    H_max = float(h(p_lim))
    denom = (M - np.arange(M)).astype(float) / M
    best = 1e9
    for H0 in np.linspace(delta, H_max, 12):
        s_min = int(np.ceil(delta / H0 * M))
        for s_idx in range(max(1, s_min), M + 1):
            hbar = H0 * s_idx / M
            if hbar < delta - 1e-9: continue
            h_vec = np.zeros(M); h_vec[:s_idx] = H0
            H_gt = (np.cumsum(h_vec[::-1])[::-1] / M) / denom
            B_cap = L_fl * hbar / gt
            for B in np.linspace(0.0, max(1e-6, B_cap * 1.1), 25):
                slack = (1.0 - c42) * B / denom
                kick = cs * float(np.mean(np.maximum(0.0, d_t * H_gt - slack)))
                val = -L_fl * hbar + kick + gt * B
                if val < best: best = val
    return best

print("\n=== EXACT ALL-n p* OF THE 6-LINE LINEAR STABILITY DOUBLE-VISE ===", flush=True)
for lam, th, t0, delta in [
    (0.822, th42, 0.330, 0.45),
    (0.822, th42, 0.330, 0.48),
    (0.825, th42, 0.330, 0.45),
    (0.828, th42, 0.330, 0.45),
    (0.822, 0.120, 0.325, 0.45),
    (0.825, 0.140, 0.320, 0.45),
]:
    lo, hi = 0.382885, 0.38340
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        L_fl, cs, gt = get_Lfloor_cstab_gam(lam, th, t0, delta, mid)
        v = min_1d_cliff(L_fl, cs, t0, delta, gt, mid)
        if v > 0: lo = mid
        else: hi = mid
    L_fl, cs, gt = get_Lfloor_cstab_gam(lam, th, t0, delta, lo)
    print(f"  lam={lam:.3f}, th={th:.4f}, t0={t0:.3f}, d={delta:.2f}: ALL-n p* = {lo:.8f} (+{lo-c42:.6f} above c42!) [Lfl={L_fl:.5f}, cs={cs:.4f}, gt={gt:.4f}]", flush=True)
