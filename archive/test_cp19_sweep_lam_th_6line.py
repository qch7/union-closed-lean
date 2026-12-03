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

def eval_L_multi(xs, ws, weights, thetas):
    """weights[0] is for E0 (theta=0), weights[1:] for thetas[1:]."""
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

def get_Lfl_cs_gt(weights, thetas, t0, delta, p_lim, fast=True):
    lam0 = weights[0]
    fl_corner = lam0 * (1.0 - 2.0 * p_lim) - (1.0 - lam0)
    fl = fl_corner
    # 2-atom scan on {x, 1}
    for x in np.linspace(0.18, p_lim, 120):
        w = (1.0 - p_lim) / (1.0 - x)
        v, H = eval_L_multi(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), weights, thetas)
        if v / H < fl: fl = v / H
    # 3-atom Nelder-Mead
    rng = np.random.default_rng(7)
    n_fl = 5 if fast else 12
    for tr in range(n_fl):
        if tr == 0: x0 = np.array([0.0, 0.2965, 1.0]); w0 = np.array([0.02, 0.86, 0.12])
        elif tr == 1: x0 = np.array([0.25, 0.35, 1.0]); w0 = np.array([0.4, 0.48, 0.12])
        else:
            x0 = np.sort(rng.uniform(0.0, 1.0, 3))
            if tr % 2 == 0: x0[2] = 1.0
            w0 = rng.dirichlet([1.0, 1.0, 1.0])
        z0 = np.concatenate([x0, np.log(w0 + 1e-6)])
        def obj_fl(z):
            xs = np.clip(z[:3], 0, 1); ws = np.exp(z[3:]-np.max(z[3:])); ws /= ws.sum()
            p = float(np.sum(ws*xs)); v, H = eval_L_multi(xs, ws, weights, thetas)
            if H < 1e-5: return 10.0
            return v/H + 100.0*max(0.0, p - p_lim)
        res = minimize(obj_fl, z0, method='Nelder-Mead', options={'maxiter': 350})
        xs = np.clip(res.x[:3], 0, 1); ws = np.exp(res.x[3:]-np.max(res.x[3:])); ws /= ws.sum()
        p = float(np.sum(ws*xs)); v, H = eval_L_multi(xs, ws, weights, thetas)
        if p <= p_lim + 1e-5 and H > 1e-5 and v/H < fl: fl = v/H
    L_fl = max(0.0, -fl) + 1e-6

    # c_stab: corner + 2-atom + 3-atom
    cs = (fl_corner + L_fl) / (1.0 - t0)
    cs_src = "corner"
    for x in np.linspace(t0 + 0.002, p_lim, 120):
        w = (1.0 - p_lim) / (1.0 - x)
        v, H = eval_L_multi(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), weights, thetas)
        wt = w * (x - t0) * float(h(x))
        if wt > 1e-8 and (v + L_fl * H) / wt < cs:
            cs = (v + L_fl * H) / wt; cs_src = f"2at({x:.3f})"
    n_cs = 10 if fast else 20
    for tr in range(n_cs):
        if tr == 0: x0 = np.array([0.2965, p_lim, 1.0]); w0 = np.array([0.75, 0.13, 0.12])
        elif tr == 1: x0 = np.array([0.2965, t0 + 0.02, 1.0]); w0 = np.array([0.75, 0.15, 0.10])
        elif tr == 2: x0 = np.array([0.0, p_lim, 1.0]); w0 = np.array([0.01, 0.98, 0.01])
        elif tr == 3: x0 = np.array([0.2965, 0.55, 1.0]); w0 = np.array([0.80, 0.08, 0.12])
        elif tr == 4: x0 = np.array([0.0, 0.85, 1.0]); w0 = np.array([0.55, 0.10, 0.35])
        else:
            x0 = np.sort(rng.uniform(0.0, 1.0, 3))
            if tr % 2 == 0: x0[2] = 1.0
            w0 = rng.dirichlet([1.0, 1.0, 1.0])
        z0 = np.concatenate([x0, np.log(w0 + 1e-6)])
        def obj_cs(z):
            xs = np.clip(z[:3], 0, 1); ws = np.exp(z[3:]-np.max(z[3:])); ws /= ws.sum()
            p = float(np.sum(ws*xs)); v, H = eval_L_multi(xs, ws, weights, thetas)
            wt = float(np.sum(ws * np.maximum(0.0, xs - t0) * h(xs)))
            if wt < 1e-5: return 10.0
            return (v + L_fl * H) / wt + 100.0 * max(0.0, p - p_lim)
        res = minimize(obj_cs, z0, method='Nelder-Mead', options={'maxiter': 450})
        xs = np.clip(res.x[:3], 0, 1); ws = np.exp(res.x[3:]-np.max(res.x[3:])); ws /= ws.sum()
        p = float(np.sum(ws*xs)); v, H = eval_L_multi(xs, ws, weights, thetas)
        wt = float(np.sum(ws * np.maximum(0.0, xs - t0) * h(xs)))
        if p <= p_lim + 1e-5 and wt > 1e-5 and (v + L_fl * H) / wt < cs:
            cs = (v + L_fl * H) / wt; cs_src = f"3at({np.round(xs,3)})"

    # gamma_tail for H <= delta (also check 3-atom with H <= delta!)
    gt = fl_corner
    for x in np.linspace(1e-4, 0.38, 250):
        w = (1.0 - p_lim) / (1.0 - x)
        H = w * float(h(x))
        if 1e-5 < H <= delta:
            v, _ = eval_L_multi(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), weights, thetas)
            if v / H < gt: gt = v / H
    # Also check mixing (0, x, 1) where mass on 0 brings H down to delta!
    # Wait: CRITICAL AUDIT! What if mu = alpha*delta_0 + beta*delta_x + gamma*delta_1 with x = 0.2965?!
    # CHECK THAT RIGHT NOW!!
    for x in np.linspace(0.05, 0.95, 60):
        hx = float(h(x))
        if hx < 1e-5: continue
        w_max = min(1.0, delta / hx, (1.0 - p_lim) / (1.0 - x) if x < 1.0 else 1.0, p_lim / x if x > 0 else 1.0)
        if w_max < 1e-5: continue
        # Maximal p = p_lim with weight w on x: w*x + w1 = p_lim => w1 = p_lim - w*x, w0 = 1 - w - w1
        for w in [w_max, 0.5 * w_max]:
            w1 = p_lim - w * x
            w0 = 1.0 - w - w1
            if w0 >= -1e-9 and w1 >= -1e-9:
                ws = np.array([max(0.0, w0), w, max(0.0, w1)])
                ws /= ws.sum()
                v, H = eval_L_multi(np.array([0.0, x, 1.0]), ws, weights, thetas)
                if H > 1e-5 and v / H < gt:
                    gt = v / H
    return L_fl, cs, gt, cs_src

def min_1d_cliff(L_fl, cs, t0, delta, gt, p_lim, M=80):
    if gt <= 0 or cs <= 0: return -1.0, None
    d_t = c42 - t0
    H_max = float(h(p_lim))
    denom = (M - np.arange(M)).astype(float) / M
    best = 1e9; binfo = None
    for H0 in np.linspace(delta, H_max, 14):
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
                if val < best:
                    best = val; binfo = (H0, s_idx/M, B)
    return best, binfo

# FIRST: HUGE ZERO-SELF-DECEPTION CHECK!
# Did adding alpha*delta_0 to Moffat (0, 0.2965, 1) with H = delta change gt?!
p_test = 0.38320
print(f"=== CRITICAL AUDIT AT p = {p_test} (INCLUDING 0-DILUTION FOR gamma_tail!!) ===", flush=True)
for lam, th, t0, delta in [
    (0.822, th42, 0.330, 0.45),
    (0.825, 0.140, 0.320, 0.45),
    (0.840, 0.180, 0.320, 0.45),
    (0.860, 0.220, 0.320, 0.45),
    (0.880, 0.260, 0.320, 0.45),
    (0.900, 0.300, 0.320, 0.45),
    (0.950, 0.400, 0.320, 0.45),
    (1.000, 0.000, 0.320, 0.45),
    (0.860, 0.350, 0.320, 0.45),
    (0.840, 0.250, 0.320, 0.45),
]:
    L_fl, cs, gt, src = get_Lfl_cs_gt([lam, 1.0 - lam], [0.0, th], t0, delta, p_test, fast=True)
    v, binfo = min_1d_cliff(L_fl, cs, t0, delta, gt, p_test)
    print(f"  lam={lam:.3f}, th={th:.3f}: Lfl={L_fl:.5f}, cs={cs:.4f}({src}), gt={gt:+.5f} => 1D_val={v:+.6f} {binfo}", flush=True)
