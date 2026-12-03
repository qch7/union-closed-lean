import numpy as np
from scipy.optimize import minimize

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

c42 = 0.382885259
th42 = 0.10604564474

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

def eval_L_multi(xs, ws, weights, thetas):
    hx = h(xs); H = float(np.sum(ws * hx))
    W0 = ws[:, None] * ws[None, :]
    X = xs[:, None]; Y = xs[None, :]
    ux = X + Y - X*Y; mx = np.maximum(X, Y)
    E0 = float(np.sum(W0 * h(ux))) - H
    val = weights[0] * E0
    if len(weights) == 1 or sum(weights[1:]) < 1e-12:
        return val, H
    Js = valid_Js(ws)
    for w, th in zip(weights[1:], thetas[1:]):
        if w < 1e-12: continue
        R = h(th * mx + (1.0 - th) * ux)
        Eth = float(np.min(np.einsum('mij,ij->m', Js, R))) - H
        val += w * Eth
    return val, H

# TEST AT p = 0.38320 (SHATTERS QUANTAVANE 0.383175260!):
# Idea A: Add convex high-H term c_hi * (H - Hc)_+ AND separate tail bound B <= rho_tail * hbar!
# Wait: FIRST check what the TRUE convex envelope of L(mu) as a function of H is, AND what B <= rho_tail * hbar gives!
p_test = 0.38320

# 1. Best pure tail ratio rho_tail(delta) = min_{weights, thetas} L_fl / gt(delta)
print(f"=== 1. BEST PURE TAIL RATIO rho_tail = L_fl / gt(delta) AT p = {p_test} ===", flush=True)
def eval_tail_ratio(weights, thetas, delta, p_lim):
    lam0 = weights[0]
    fl = lam0 * (1.0 - 2.0 * p_lim) - (1.0 - lam0)
    for x in np.linspace(0.20, p_lim, 150):
        w = (1.0 - p_lim) / (1.0 - x)
        v, H = eval_L_multi(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), weights, thetas)
        if v / H < fl: fl = v / H
    L_fl = max(0.0, -fl) + 1e-6

    gt = lam0 * (1.0 - 2.0 * p_lim) - (1.0 - lam0)
    for x in np.linspace(1e-4, p_lim, 250):
        w = (1.0 - p_lim) / (1.0 - x)
        H = w * float(h(x))
        if 1e-5 < H <= delta + 1e-9:
            v, _ = eval_L_multi(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), weights, thetas)
            if v / H < gt: gt = v / H
    for x in np.linspace(0.05, 0.95, 50):
        hx = float(h(x))
        if hx < 1e-5: continue
        w_max = min(1.0, delta / hx, (1.0 - p_lim) / (1.0 - x), p_lim / x)
        if w_max < 1e-5: continue
        w = w_max; w1 = p_lim - w * x; w0 = 1.0 - w - w1
        if w0 >= -1e-9 and w1 >= -1e-9:
            ws = np.array([max(0.0, w0), w, max(0.0, w1)]); ws /= ws.sum()
            v, H = eval_L_multi(np.array([0.0, x, 1.0]), ws, weights, thetas)
            if H > 1e-5 and v / H < gt: gt = v / H
    return L_fl, gt, (L_fl / gt if gt > 0 else 999.0)

for delta in [0.40, 0.45, 0.50, 0.55]:
    best_rho = 999.0; best_cfg = None
    for lam in [0.818, 0.822, 0.826, 0.830, 0.840]:
        for th in [0.09, 0.106, 0.12]:
            Lfl, gt, rho = eval_tail_ratio([lam, 1-lam], [0.0, th], delta, p_test)
            if rho < best_rho:
                best_rho = rho; best_cfg = (lam, th, Lfl, gt)
    print(f"  delta={delta:.2f}: best rho_tail = {best_rho:.5f} at lam={best_cfg[0]}, th={best_cfg[1]} (Lfl={best_cfg[2]:.5f}, gt={best_cfg[3]:.5f})", flush=True)

# 2. NOW CHECK: For a given (weights, thetas, t0), what is the EXACT tradeoff between c_hi (at Hc) and c_stab?!
# Specifically, for ALL mu with p(mu) <= p_lim:
#   L(mu) + L_fl * H(mu) >= c_hi * (H(mu) - Hc)_+ + c_stab * int (x - t0)_+ h(x) dmu
# Check at lam=0.825..0.845, th=0.12..0.22, AND multi-theta!
print(f"\n=== 2. HIGH-H CONVEX CRUSHER + LINEAR STABILITY AT p = {p_test} ===", flush=True)

def eval_with_chi(weights, thetas, t0, Hc, c_hi, p_lim):
    lam0 = weights[0]
    fl_corner = lam0 * (1.0 - 2.0 * p_lim) - (1.0 - lam0)
    fl = fl_corner
    for x in np.linspace(0.18, p_lim, 150):
        w = (1.0 - p_lim) / (1.0 - x)
        v, H = eval_L_multi(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), weights, thetas)
        if v / H < fl: fl = v / H
    L_fl = max(0.0, -fl) + 1e-6

    # Verify c_hi alone is feasible (even without c_stab), and find max c_stab given c_hi!
    cs = (fl_corner + L_fl) / (1.0 - t0)
    for x in np.linspace(0.20, p_lim, 200):
        w = (1.0 - p_lim) / (1.0 - x)
        v, H = eval_L_multi(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), weights, thetas)
        rem = v + L_fl * H - c_hi * max(0.0, H - Hc)
        wt = w * max(0.0, x - t0) * float(h(x))
        if rem < -1e-9:
            return L_fl, -1.0
        if wt > 1e-8 and rem / wt < cs:
            cs = rem / wt
    # 3-atom adversarial check
    rng = np.random.default_rng(11)
    for tr in range(18):
        if tr == 0: x0 = np.array([0.2965, p_lim, 1.0]); w0 = np.array([0.70, 0.20, 0.10])
        elif tr == 1: x0 = np.array([0.2965, t0 + 0.02, 1.0]); w0 = np.array([0.75, 0.15, 0.10])
        elif tr == 2: x0 = np.array([0.0, p_lim, 1.0]); w0 = np.array([0.01, 0.98, 0.01])
        elif tr == 3: x0 = np.array([0.33, p_lim, 1.0]); w0 = np.array([0.5, 0.45, 0.05])
        else:
            x0 = np.sort(rng.uniform(0.0, 1.0, 3))
            if tr % 2 == 0: x0[2] = 1.0
            w0 = rng.dirichlet([1.0, 1.0, 1.0])
        z0 = np.concatenate([x0, np.log(w0 + 1e-6)])
        def obj(z):
            xs = np.clip(z[:3], 0, 1); ws = np.exp(z[3:]-np.max(z[3:])); ws /= ws.sum()
            p = float(np.sum(ws*xs)); v, H = eval_L_multi(xs, ws, weights, thetas)
            rem = v + L_fl * H - c_hi * max(0.0, H - Hc)
            wt = float(np.sum(ws * np.maximum(0.0, xs - t0) * h(xs)))
            if wt < 1e-5:
                return (10.0 if rem >= 0 else rem * 1e4) + 100.0 * max(0.0, p - p_lim)
            return rem / wt + 100.0 * max(0.0, p - p_lim)
        res = minimize(obj, z0, method='Nelder-Mead', options={'maxiter': 450})
        xs = np.clip(res.x[:3], 0, 1); ws = np.exp(res.x[3:]-np.max(res.x[3:])); ws /= ws.sum()
        p = float(np.sum(ws*xs)); v, H = eval_L_multi(xs, ws, weights, thetas)
        rem = v + L_fl * H - c_hi * max(0.0, H - Hc)
        wt = float(np.sum(ws * np.maximum(0.0, xs - t0) * h(xs)))
        if p <= p_lim + 1e-5:
            if rem < -1e-6 and wt < 1e-5: return L_fl, -1.0
            if wt > 1e-5 and rem / wt < cs: cs = rem / wt
    return L_fl, cs

def min_1d_cliff_chi(L_fl, cs, Hc, c_hi, t0, delta, gt, rho_tail, p_lim, M=80):
    if cs <= 0: return -1.0, None
    d_t = c42 - t0
    H_max = float(h(p_lim))
    denom = (M - np.arange(M)).astype(float) / M
    best = 1e9; binfo = None
    for H0 in np.linspace(delta, H_max, 24):
        s_min = int(np.ceil(delta / H0 * M))
        for s_idx in range(max(1, s_min), M + 1):
            hbar = H0 * s_idx / M
            if hbar < delta - 1e-9: continue
            h_vec = np.zeros(M); h_vec[:s_idx] = H0
            H_gt = (np.cumsum(h_vec[::-1])[::-1] / M) / denom
            hi_term = c_hi * max(0.0, H0 - Hc) * (s_idx / M)
            B_cap = min(rho_tail * hbar, (L_fl * hbar / gt if gt > 0 else 1e9))
            for B in np.linspace(0.0, max(1e-6, B_cap), 25):
                slack = (1.0 - c42) * B / denom
                kick = cs * float(np.mean(np.maximum(0.0, d_t * H_gt - slack)))
                val = -L_fl * hbar + hi_term + kick + gt * B
                if val < best:
                    best = val; binfo = (round(H0, 4), round(s_idx/M, 4), round(B, 5))
    return best, binfo

# Use rho_tail at delta = 0.45 from best tail inequality (approx 0.041)
for lam, th, t0, Hc, c_hi in [
    (0.825, 0.140, 0.320, 0.80, 0.000),
    (0.825, 0.140, 0.320, 0.82, 0.004),
    (0.825, 0.140, 0.320, 0.85, 0.008),
    (0.830, 0.160, 0.320, 0.82, 0.005),
    (0.830, 0.160, 0.320, 0.84, 0.010),
    (0.835, 0.180, 0.320, 0.82, 0.008),
    (0.835, 0.180, 0.320, 0.84, 0.012),
    (0.825, 0.140, 0.325, 0.83, 0.006),
]:
    L_fl, cs = eval_with_chi([lam, 1-lam], [0.0, th], t0, Hc, c_hi, p_test)
    _, gt, _ = eval_tail_ratio([lam, 1-lam], [0.0, th], 0.45, p_test)
    v, binfo = min_1d_cliff_chi(L_fl, cs, Hc, c_hi, t0, 0.45, gt, 0.0416, p_test)
    tag = "  <=== SHATTERS 0.38320 (> QUANTAVANE 0.383175260)!!" if v > 0 else ""
    print(f"  lam={lam:.3f}, th={th:.3f}, t0={t0:.3f}, Hc={Hc:.2f}, chi={c_hi:.3f}: Lfl={L_fl:.5f}, cs={cs:.4f}, gt={gt:.4f} => 1D={v:+.6f} {binfo}{tag}", flush=True)
