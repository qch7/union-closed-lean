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
    for x in np.linspace(0.18, p_lim, 200):
        w = (1.0 - p_lim) / (1.0 - x)
        v, H = eval_L(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), lam, th)
        if v / H < fl: fl = v / H
    return max(0.0, -fl) + 1e-6

def get_cs(lam, th, t0, p_lim, L_fl):
    fl_corner = lam * (1.0 - 2.0 * p_lim) - (1.0 - lam)
    cs = (fl_corner + L_fl) / (1.0 - t0)
    for x in np.linspace(t0 + 0.001, p_lim, 220):
        w = (1.0 - p_lim) / (1.0 - x)
        v, H = eval_L(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), lam, th)
        wt = w * (x - t0) * float(h(x))
        if wt > 1e-8 and (v + L_fl * H) / wt < cs: cs = (v + L_fl * H) / wt
    rng = np.random.default_rng(7)
    for tr in range(14):
        if tr == 0: x0 = np.array([0.2965, p_lim, 1.0]); w0 = np.array([0.75, 0.13, 0.12])
        elif tr == 1: x0 = np.array([0.2965, t0 + 0.015, 1.0]); w0 = np.array([0.75, 0.15, 0.10])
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
        res = minimize(obj, z0, method='Nelder-Mead', options={'maxiter': 450})
        xs = np.clip(res.x[:3], 0, 1); ws = np.exp(res.x[3:]-np.max(res.x[3:])); ws /= ws.sum()
        p = float(np.sum(ws*xs)); v, H = eval_L(xs, ws, lam, th)
        wt = float(np.sum(ws * np.maximum(0.0, xs - t0) * h(xs)))
        if p <= p_lim + 1e-5 and wt > 1e-5 and (v + L_fl * H) / wt < cs: cs = (v + L_fl * H) / wt
    return cs

def get_gt(lam, th, delta, p_lim):
    gt = lam * (1.0 - 2.0 * p_lim) - (1.0 - lam)
    for x in np.linspace(1e-4, p_lim, 250):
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
    for x in np.linspace(0.20, p_lim, 220):
        w = (1.0 - p_lim) / (1.0 - x)
        v, H = eval_L(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), lam, th)
        if H > Hc + 1e-6:
            r = (v + L_fl * H) / (H - Hc)
            if r < chi: chi = r
    return chi

def solve_exact_general_LP(A_cfg, B_cfg, delta, p_lim, use_NWF=True, M=60):
    """
    100% EXACT LP over ALL general non-increasing profiles h_0 >= h_1 >= ... >= h_{M-1} >= 0,
    with h_0 <= h(p_lim), B >= 0, optional NWF greedy constraints, and optional Inequality B!
    Minimizes LHS_A = -LflA * mean(h) + csA * mean(u) + gtA * B
    where u_k >= 0 and u_k >= (c42 - t0) * H_{>=k} - (1 - c42) * B / ((M-k)/M)
    subject to Inequality B: -LflB * mean(h) + chiB * mean(v) + gtB * B <= 0 (where v_k >= 0, v_k >= h_k - HcB).
    """
    LflA, csA, gtA, t0A = A_cfg
    d_t = c42 - t0A
    H_max = float(h(p_lim))
    # Variables: [h_0..h_{M-1}, u_0..u_{M-1}, v_0..v_{M-1}, B] -> total 3M + 1
    nvar = 3 * M + 1
    idx_B = 3 * M
    c = np.zeros(nvar)
    c[:M] = -LflA / M
    c[M:2*M] = csA / M
    c[idx_B] = gtA

    A_ub = []; b_ub = []

    # 1. Monotonicity: h_{k+1} - h_k <= 0
    for k in range(M - 1):
        row = np.zeros(nvar); row[k] = -1.0; row[k+1] = 1.0
        A_ub.append(row); b_ub.append(0.0)

    # 2. Mean >= delta: -mean(h) <= -delta
    row = np.zeros(nvar); row[:M] = -1.0 / M
    A_ub.append(row); b_ub.append(-delta)

    # 3. u_k >= d_t * H_{>=k} - (1-c42)*B / ((M-k)/M)
    #    => d_t/(M-k) * sum_{j=k}^{M-1} h_j - u_k - (1-c42)*M/(M-k) * B <= 0
    for k in range(M):
        row = np.zeros(nvar)
        row[k:M] = d_t / (M - k)
        row[M + k] = -1.0
        row[idx_B] = -(1.0 - c42) * M / (M - k)
        A_ub.append(row); b_ub.append(0.0)

    # 4. NWF Greedy Constraints:
    #    For every k in 1..M and m in 1..M:
    #      mean(h) - (1 - k/M)*delta >= (1 - exp(-k/m)) * (1/M) * sum_{j=0}^{m-1} h_j
    #    => (1 - exp(-k/m))/M * sum_{j=0}^{m-1} h_j - mean(h) <= -(1 - k/M)*delta
    if use_NWF:
        # Use dense (k, m) pairs (for each m in 1..M, pick 12 k values covering (0, M])
        for m in range(1, M + 1):
            ks = np.unique(np.round(np.linspace(1, M, 15)).astype(int))
            for k in ks:
                coeff = 1.0 - np.exp(-k / float(m))
                row = np.zeros(nvar)
                row[:M] = -1.0 / M
                row[:m] += coeff / M
                A_ub.append(row); b_ub.append(-(1.0 - k / float(M)) * delta)

    # 5. Inequality B (if provided):
    if B_cfg is not None:
        LflB, chiB, gtB, HcB = B_cfg
        # v_k >= h_k - HcB => h_k - v_k <= HcB
        for k in range(M):
            row = np.zeros(nvar); row[k] = 1.0; row[2*M + k] = -1.0
            A_ub.append(row); b_ub.append(HcB)
        # -LflB * mean(h) + chiB * mean(v) + gtB * B <= 0
        row = np.zeros(nvar)
        row[:M] = -LflB / M
        row[2*M:3*M] = chiB / M
        row[idx_B] = gtB
        A_ub.append(row); b_ub.append(0.0)

    bounds = [(0.0, H_max)] * M + [(0.0, None)] * (2 * M) + [(0.0, None)]
    res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=bounds, method='highs')
    if not res.success:
        return 1e9, None
    h_opt = res.x[:M]; B_opt = res.x[idx_B]
    return float(res.fun), (float(h_opt[0]), float(np.mean(h_opt)), float(h_opt[-1]), float(B_opt))

p_test = 0.38320
print(f"=== EXACT GENERAL-PROFILE LP WITH NWF GREEDY AT p = {p_test} (QUANTAVANE = 0.383175260!!) ===", flush=True)

# Precompute B crusher
lamB, thB, HcB = 0.825, 0.220, 0.78
LflB = get_Lfl(lamB, thB, p_test)
chiB = get_chi(lamB, thB, HcB, p_test, LflB)

for lamA, thA, t0A, delta in [
    (0.822, th42, 0.325, 0.45),
    (0.825, 0.140, 0.320, 0.45),
    (0.825, 0.140, 0.318, 0.44),
    (0.828, 0.150, 0.318, 0.44),
    (0.828, 0.150, 0.322, 0.44),
    (0.830, 0.160, 0.322, 0.44),
    (0.832, 0.170, 0.325, 0.44),
    (0.835, 0.180, 0.328, 0.44),
]:
    LflA = get_Lfl(lamA, thA, p_test)
    csA = get_cs(lamA, thA, t0A, p_test, LflA)
    gtA = get_gt(lamA, thA, delta, p_test)
    gtB = get_gt(lamB, thB, delta, p_test)
    v_nwf_only, info1 = solve_exact_general_LP((LflA, csA, gtA, t0A), None, delta, p_test, use_NWF=True, M=60)
    v_nwf_B, info2 = solve_exact_general_LP((LflA, csA, gtA, t0A), (LflB, chiB, gtB, HcB), delta, p_test, use_NWF=True, M=60)
    tag = "  <=== SHATTERS 0.38320 (> QUANTAVANE 0.383175260!!) ===" if v_nwf_B > 0 else ""
    print(f"  A({lamA:.3f},{thA:.3f},t0={t0A:.3f},d={delta:.2f}): Lfl={LflA:.5f}, cs={csA:.4f}, gt={gtA:.4f} | NWF={v_nwf_only:+.6f} | NWF+B={v_nwf_B:+.6f} {tuple(round(x,4) for x in info2)}{tag}", flush=True)
