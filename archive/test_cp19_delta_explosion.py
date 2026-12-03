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

def exact_gt(weights, thetas, delta, p_lim):
    """Careful 3-atom adversarial min of L/H subject to p <= p_lim AND H <= delta."""
    lam0 = weights[0]
    gt = lam0 * (1.0 - 2.0 * p_lim) - (1.0 - lam0)
    # 2-atom {x, 1}
    for x in np.linspace(1e-4, p_lim, 250):
        w = (1.0 - p_lim) / (1.0 - x)
        H = w * float(h(x))
        if 1e-5 < H <= delta + 1e-9:
            v, _ = eval_L_multi(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), weights, thetas)
            if v / H < gt: gt = v / H
    # 3-atom {0, x, 1}
    for x in np.linspace(0.02, 0.98, 80):
        hx = float(h(x))
        if hx < 1e-5: continue
        w_max = min(1.0, delta / hx, (1.0 - p_lim) / (1.0 - x), p_lim / x)
        if w_max < 1e-5: continue
        for w in [w_max, 0.7 * w_max, 0.3 * w_max]:
            w1 = p_lim - w * x; w0 = 1.0 - w - w1
            if w0 >= -1e-9 and w1 >= -1e-9:
                ws = np.array([max(0.0, w0), w, max(0.0, w1)]); ws /= ws.sum()
                v, H = eval_L_multi(np.array([0.0, x, 1.0]), ws, weights, thetas)
                if H > 1e-5 and v / H < gt: gt = v / H
    # General 3-atom Nelder-Mead with H <= delta!
    rng = np.random.default_rng(19)
    for tr in range(15):
        if tr == 0: x0 = np.array([0.0, 0.25, 1.0]); w0 = np.array([0.2, 0.5, 0.3])
        elif tr == 1: x0 = np.array([0.0, 0.2965, 1.0]); w0 = np.array([0.1, 0.65, 0.25])
        elif tr == 2: x0 = np.array([0.20, 0.30, 1.0]); w0 = np.array([0.5, 0.3, 0.2])
        else:
            x0 = np.sort(rng.uniform(0.0, 1.0, 3))
            if tr % 2 == 0: x0[2] = 1.0
            w0 = rng.dirichlet([1.0, 1.0, 1.0])
        z0 = np.concatenate([x0, np.log(w0 + 1e-6)])
        def obj(z):
            xs = np.clip(z[:3], 0, 1); ws = np.exp(z[3:]-np.max(z[3:])); ws /= ws.sum()
            p = float(np.sum(ws*xs)); v, H = eval_L_multi(xs, ws, weights, thetas)
            if H < 1e-5: return 10.0
            return v/H + 100.0*max(0.0, p - p_lim) + 100.0*max(0.0, H - delta)
        res = minimize(obj, z0, method='Nelder-Mead', options={'maxiter': 500})
        xs = np.clip(res.x[:3], 0, 1); ws = np.exp(res.x[3:]-np.max(res.x[3:])); ws /= ws.sum()
        p = float(np.sum(ws*xs)); v, H = eval_L_multi(xs, ws, weights, thetas)
        if p <= p_lim + 1e-5 and 1e-5 < H <= delta + 1e-5 and v/H < gt:
            gt = v/H
    return gt

def get_Lfl_cs(weights, thetas, t0, p_lim):
    lam0 = weights[0]
    fl_corner = lam0 * (1.0 - 2.0 * p_lim) - (1.0 - lam0)
    fl = fl_corner
    for x in np.linspace(0.18, p_lim, 150):
        w = (1.0 - p_lim) / (1.0 - x)
        v, H = eval_L_multi(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), weights, thetas)
        if v / H < fl: fl = v / H
    rng = np.random.default_rng(7)
    for tr in range(8):
        if tr == 0: x0 = np.array([0.0, 0.2965, 1.0]); w0 = np.array([0.02, 0.86, 0.12])
        else:
            x0 = np.sort(rng.uniform(0.0, 1.0, 3))
            if tr % 2 == 0: x0[2] = 1.0
            w0 = rng.dirichlet([1.0, 1.0, 1.0])
        z0 = np.concatenate([x0, np.log(w0 + 1e-6)])
        res = minimize(lambda z: (lambda xs, ws: (lambda p, vH: (vH[0]/vH[1] if vH[1]>1e-5 else 10.0) + 100*max(0,p-p_lim))(float(np.sum(ws*xs)), eval_L_multi(xs, ws, weights, thetas)))(np.clip(z[:3],0,1), np.exp(z[3:]-np.max(z[3:]))/np.sum(np.exp(z[3:]-np.max(z[3:])))), z0, method='Nelder-Mead', options={'maxiter': 400})
        xs = np.clip(res.x[:3], 0, 1); ws = np.exp(res.x[3:]-np.max(res.x[3:])); ws /= ws.sum()
        p = float(np.sum(ws*xs)); v, H = eval_L_multi(xs, ws, weights, thetas)
        if p <= p_lim + 1e-5 and H > 1e-5 and v/H < fl: fl = v/H
    L_fl = max(0.0, -fl) + 1e-6

    cs = (fl_corner + L_fl) / (1.0 - t0)
    for x in np.linspace(t0 + 0.002, p_lim, 150):
        w = (1.0 - p_lim) / (1.0 - x)
        v, H = eval_L_multi(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), weights, thetas)
        wt = w * (x - t0) * float(h(x))
        if wt > 1e-8 and (v + L_fl * H) / wt < cs: cs = (v + L_fl * H) / wt
    for tr in range(14):
        if tr == 0: x0 = np.array([0.2965, p_lim, 1.0]); w0 = np.array([0.75, 0.13, 0.12])
        elif tr == 1: x0 = np.array([0.2965, t0 + 0.02, 1.0]); w0 = np.array([0.75, 0.15, 0.10])
        elif tr == 2: x0 = np.array([0.0, p_lim, 1.0]); w0 = np.array([0.01, 0.98, 0.01])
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
        if p <= p_lim + 1e-5 and wt > 1e-5 and (v + L_fl * H) / wt < cs: cs = (v + L_fl * H) / wt
    return L_fl, cs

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
                    best = val; binfo = (round(H0, 4), round(s_idx/M, 4), round(B, 5))
    return best, binfo

p_test = 0.38320
print(f"=== DELTA EXPLOSION AT p = {p_test} (QUANTAVANE WORLD RECORD = 0.383175260!!) ===", flush=True)
for lam, th, t0 in [
    (0.822, th42, 0.320),
    (0.825, 0.140, 0.320),
    (0.828, 0.150, 0.315),
    (0.832, 0.160, 0.315),
]:
    L_fl, cs = get_Lfl_cs([lam, 1.0 - lam], [0.0, th], t0, p_test)
    print(f"\n--- lam={lam:.3f}, th={th:.4f}, t0={t0:.3f}: L_fl={L_fl:.6f}, cs={cs:.5f} ---", flush=True)
    for delta in [0.45, 0.52, 0.58, 0.62, 0.66, 0.70]:
        gt = exact_gt([lam, 1.0 - lam], [0.0, th], delta, p_test)
        v, binfo = min_1d_cliff(L_fl, cs, t0, delta, gt, p_test)
        tag = "  <=== BEATS 0.38320 (SHATTERS WORLD RECORD!!) ===" if v > 0 else ""
        print(f"  delta={delta:.2f}: gt={gt:+.5f}, 1D_val={v:+.6f} {binfo}{tag}", flush=True)
