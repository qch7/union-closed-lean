import numpy as np
from scipy.optimize import minimize, linprog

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

def eval_L(xs, ws, lam, th):
    hx = h(xs); H = float(np.sum(ws * hx))
    W0 = ws[:, None] * ws[None, :]
    X = xs[:, None]; Y = xs[None, :]
    ux = X + Y - X*Y; mx = np.maximum(X, Y)
    E0 = float(np.sum(W0 * h(ux))) - H
    if lam >= 1.0 - 1e-12: return E0, H
    Js = valid_Js(ws)
    R = h(th * mx + (1.0 - th) * ux)
    Eth = float(np.min(np.einsum('mij,ij->m', Js, R))) - H
    return lam * E0 + (1.0 - lam) * Eth, H

def get_Lfl(lam, th, p_lim):
    fl = lam * (1.0 - 2.0 * p_lim) - (1.0 - lam)
    for x in np.linspace(0.15, p_lim, 240):
        w = (1.0 - p_lim) / (1.0 - x)
        v, H = eval_L(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), lam, th)
        if v / H < fl: fl = v / H
    return max(0.0, -fl) + 1e-6

def get_cs(lam, th, t0, p_lim, L_fl):
    fl_corner = lam * (1.0 - 2.0 * p_lim) - (1.0 - lam)
    cs = (fl_corner + L_fl) / (1.0 - t0)
    src = "corner"
    for x in np.linspace(t0 + 0.001, p_lim, 240):
        w = (1.0 - p_lim) / (1.0 - x)
        v, H = eval_L(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), lam, th)
        wt = w * (x - t0) * float(h(x))
        if wt > 1e-8 and (v + L_fl * H) / wt < cs:
            cs = (v + L_fl * H) / wt; src = f"2at({x:.3f})"
    rng = np.random.default_rng(7)
    for tr in range(18):
        if tr == 0: x0 = np.array([0.2965, p_lim, 1.0]); w0 = np.array([0.75, 0.13, 0.12])
        elif tr == 1: x0 = np.array([0.2965, t0 + 0.015, 1.0]); w0 = np.array([0.75, 0.15, 0.10])
        elif tr == 2: x0 = np.array([0.2965, t0 + 0.04, 1.0]); w0 = np.array([0.75, 0.15, 0.10])
        elif tr == 3: x0 = np.array([0.0, p_lim, 1.0]); w0 = np.array([0.01, 0.98, 0.01])
        else:
            x0 = np.sort(rng.uniform(0.0, 1.0, 3))
            if tr % 2 == 0: x0[2] = 1.0
            w0 = rng.dirichlet([1.0, 1.0, 1.0])
        z0 = np.concatenate([x0, np.log(w0 + 1e-6)])
        def obj(z):
            xs = np.clip(z[:3], 0, 1); ws = np.exp(z[3:]-np.max(z[3:])); ws /= ws.sum()
            p = float(np.sum(ws*xs)); v, H = eval_L(xs, ws, lam, th)
            wt = float(np.sum(ws * np.maximum(0.0, xs - t0) * h(xs)))
            if wt < 1e-5: return 10.0
            return (v + L_fl * H) / wt + 100.0 * max(0.0, p - p_lim)
        res = minimize(obj, z0, method='Nelder-Mead', options={'maxiter': 500})
        xs = np.clip(res.x[:3], 0, 1); ws = np.exp(res.x[3:]-np.max(res.x[3:])); ws /= ws.sum()
        p = float(np.sum(ws*xs)); v, H = eval_L(xs, ws, lam, th)
        wt = float(np.sum(ws * np.maximum(0.0, xs - t0) * h(xs)))
        if p <= p_lim + 1e-5 and wt > 1e-5 and (v + L_fl * H) / wt < cs:
            cs = (v + L_fl * H) / wt; src = f"3at({np.round(xs,3)})"
    return cs, src

def get_gt(lam, th, delta, p_lim):
    gt = lam * (1.0 - 2.0 * p_lim) - (1.0 - lam)
    for x in np.linspace(1e-4, p_lim, 260):
        w = (1.0 - p_lim) / (1.0 - x)
        H = w * float(h(x))
        if 1e-5 < H <= delta + 1e-9:
            v, _ = eval_L(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), lam, th)
            if v / H < gt: gt = v / H
    for x in np.linspace(0.05, 0.95, 60):
        hx = float(h(x))
        if hx < 1e-5: continue
        w_max = min(1.0, delta / hx, (1.0 - p_lim) / (1.0 - x), p_lim / x)
        if w_max < 1e-5: continue
        for w in [w_max, 0.6 * w_max]:
            w1 = p_lim - w * x; w0 = 1.0 - w - w1
            if w0 >= -1e-9 and w1 >= -1e-9:
                ws = np.array([max(0.0, w0), w, max(0.0, w1)]); ws /= ws.sum()
                v, H = eval_L(np.array([0.0, x, 1.0]), ws, lam, th)
                if H > 1e-5 and v / H < gt: gt = v / H
    return gt

def get_chi(lam, th, Hc, p_lim, L_fl):
    chi = 1e9
    for x in np.linspace(0.20, p_lim, 240):
        w = (1.0 - p_lim) / (1.0 - x)
        v, H = eval_L(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), lam, th)
        if H > Hc + 1e-6:
            r = (v + L_fl * H) / (H - Hc)
            if r < chi: chi = r
    return chi

def check_simultaneous_system(A_cfgs, B_cfgs, C_cfgs, delta, p_lim, M=60):
    H_max = float(h(p_lim))
    nA = len(A_cfgs); nB = len(B_cfgs)
    nvar = M + nA * M + nB * M + 2
    idx_B = M + nA * M + nB * M; idx_t = idx_B + 1
    c = np.zeros(nvar); c[idx_t] = 1.0
    A_ub = []; b_ub = []

    for k in range(M - 1):
        row = np.zeros(nvar); row[k] = -1.0; row[k+1] = 1.0
        A_ub.append(row); b_ub.append(0.0)
    row = np.zeros(nvar); row[:M] = -1.0 / M
    A_ub.append(row); b_ub.append(-delta)

    for m in range(1, M + 1):
        ks = np.unique(np.round(np.linspace(1, M, 15)).astype(int))
        for k in ks:
            coeff = 1.0 - np.exp(-k / float(m))
            row = np.zeros(nvar); row[:M] = -1.0 / M; row[:m] += coeff / M
            A_ub.append(row); b_ub.append(-(1.0 - k / float(M)) * delta)

    for ia, (Lfl, cs, gt, t0) in enumerate(A_cfgs):
        off = M + ia * M; d_t = c42 - t0
        for k in range(M):
            row = np.zeros(nvar); row[k:M] = d_t / (M - k); row[off + k] = -1.0; row[idx_B] = -(1.0 - c42) * M / (M - k)
            A_ub.append(row); b_ub.append(0.0)
        row = np.zeros(nvar); row[:M] = -Lfl / M; row[off:off+M] = cs / M; row[idx_B] = gt; row[idx_t] = -1.0
        A_ub.append(row); b_ub.append(0.0)

    for ib, (Lfl, chi, gt, Hc) in enumerate(B_cfgs):
        off = M + nA * M + ib * M
        for k in range(M):
            row = np.zeros(nvar); row[k] = 1.0; row[off + k] = -1.0
            A_ub.append(row); b_ub.append(Hc)
        row = np.zeros(nvar); row[:M] = -Lfl / M; row[off:off+M] = chi / M; row[idx_B] = gt; row[idx_t] = -1.0
        A_ub.append(row); b_ub.append(0.0)

    for (Lfl, gt) in C_cfgs:
        row = np.zeros(nvar); row[:M] = -Lfl / M; row[idx_B] = gt; row[idx_t] = -1.0
        A_ub.append(row); b_ub.append(0.0)

    bounds = [(0.0, H_max)] * M + [(0.0, None)] * (nA * M + nB * M + 1) + [(None, None)]
    res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=bounds, method='highs')
    if not res.success: return 1e9, None
    h_opt = res.x[:M]; B_opt = res.x[idx_B]
    return float(res.fun), (round(float(h_opt[0]),4), round(float(np.mean(h_opt)),4), round(float(h_opt[-1]),4), round(float(B_opt),5))

for p_test in [0.38318, 0.38320, 0.38322, 0.38325, 0.38328]:
    print(f"\n================ TESTING WORLD RECORD SHATTER AT p = {p_test:.5f} ================", flush=True)
    A_specs = [
        (0.836, 0.160, 0.332),
        (0.840, 0.170, 0.335),
        (0.840, 0.180, 0.330),
        (0.844, 0.190, 0.335),
        (0.848, 0.180, 0.3375),
    ]
    B_specs = [
        (0.825, 0.160, 0.80),
        (0.825, 0.220, 0.78),
        (0.830, 0.220, 0.84),
        (0.830, 0.220, 0.88),
        (0.830, 0.220, 0.92),
    ]
    C_specs = [(0.822, th42), (0.826, th42), (0.835, th42), (0.850, th42)]
    A_base = []
    for lam, th, t0 in A_specs:
        Lfl = get_Lfl(lam, th, p_test)
        cs, src = get_cs(lam, th, t0, p_test, Lfl)
        A_base.append((lam, th, t0, Lfl, cs, src))
        print(f"  A({lam:.3f},{th:.3f},t0={t0:.4f}): Lfl={Lfl:.6f}, cs={cs:.5f}({src}), score={cs*(c42-t0)/Lfl:.4f}", flush=True)
    B_base = [(lam, th, Hc, Lfl := get_Lfl(lam, th, p_test), get_chi(lam, th, Hc, p_test, Lfl)) for lam, th, Hc in B_specs]
    C_base = [(lam, th, get_Lfl(lam, th, p_test)) for lam, th in C_specs]

    for delta in [0.35, 0.38, 0.40, 0.42]:
        A_cfgs = [(Lfl, cs, get_gt(lam, th, delta, p_test), t0) for lam, th, t0, Lfl, cs, _ in A_base]
        B_cfgs = [(Lfl, chi, get_gt(lam, th, delta, p_test), Hc) for lam, th, Hc, Lfl, chi in B_base]
        C_cfgs = [(Lfl, get_gt(lam, th, delta, p_test)) for lam, th, Lfl in C_base]
        t_val, info = check_simultaneous_system(A_cfgs, B_cfgs, C_cfgs, delta, p_test, M=60)
        tag = "  <=== SHATTERS p!! WORLD RECORD BROKEN!!" if t_val > 0 else ""
        print(f"  delta={delta:.2f}: min_max_LHS = {t_val:+.6f} (h0,hbar,hN,B)={info}{tag}", flush=True)
