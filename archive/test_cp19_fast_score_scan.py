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

def eval_L_2at(xs, p_lim, weights, thetas):
    """Fast exact vectorized 2-atom {x, 1} evaluation for all x in xs."""
    # For 2-atom {x, 1}: w = (1-p)/(1-x) on x, 1-w on 1.
    # For 2-atom, PSD J with J1=mu, J>=0 has 1D param s in [0, 1]: J = (1-s) mu mu^T + s diag(mu)
    # Since R(x, 1) = R(1, x) = R(1, 1) = 0, <R, J> = J_xx * R(x, x)!
    # Min J_xx is w^2 (i.e. s=0, J = mu mu^T)!
    w = (1.0 - p_lim) / (1.0 - xs)
    hx = h(xs)
    H = w * hx
    ux = 2.0 * xs - xs * xs
    E0 = (w * w) * h(ux) - H
    val = weights[0] * E0
    for wt, th in zip(weights[1:], thetas[1:]):
        if wt < 1e-12: continue
        rxx = th * xs + (1.0 - th) * ux
        Eth = (w * w) * h(rxx) - H
        val += wt * Eth
    return val, H, w

p_test = 0.38325
xs = np.linspace(0.15, p_test, 500)
hx = h(xs)

print(f"=== FAST 2-ATOM SCAN OF MAX cs*(c42 - t0)/Lfl AT p = {p_test:.5f} ===", flush=True)
best_list = []
for lam in np.linspace(0.812, 0.94, 33):
    for th in np.linspace(0.08, 0.45, 38):
        val, H, w = eval_L_2at(xs, p_test, [lam, 1.0 - lam], [0.0, th])
        fl_corner = lam * (1.0 - 2.0 * p_test) - (1.0 - lam)
        fl = min(fl_corner, float(np.min(val / H)))
        L_fl = max(0.0, -fl) + 1e-7
        # Best t0 in [0.30, 0.365]
        for t0 in np.linspace(0.305, 0.360, 23):
            cs_c = (fl_corner + L_fl) / (1.0 - t0)
            mask = xs > t0 + 1e-4
            wt = w[mask] * (xs[mask] - t0) * hx[mask]
            cs_2 = float(np.min((val[mask] + L_fl * H[mask]) / wt))
            cs = min(cs_c, cs_2)
            score = cs * (c42 - t0) / L_fl
            if score > 2.85:
                best_list.append((score, lam, th, t0, L_fl, cs))

best_list.sort(reverse=True)
print(f"Top 15 single-(lam, th, t0) by cs*(c42-t0)/Lfl at p={p_test}:", flush=True)
seen = set()
cnt = 0
for sc, lam, th, t0, Lfl, cs in best_list:
    key = (round(lam, 2), round(th, 2))
    if key in seen: continue
    seen.add(key)
    print(f"  score={sc:.4f} | lam={lam:.4f}, th={th:.4f}, t0={t0:.4f} | Lfl={Lfl:.6f}, cs={cs:.5f}", flush=True)
    cnt += 1
    if cnt >= 15: break

# ALSO TEST 2-THETA: lam0 E_0 + lam1 E_{th1} + lam2 E_{th2}!
print(f"\n=== FAST 2-THETA SCAN AT p = {p_test:.5f} ===", flush=True)
best2 = []
for lam0 in [0.815, 0.820, 0.825, 0.830, 0.840, 0.855, 0.875, 0.900]:
    rem = 1.0 - lam0
    for frac in [0.2, 0.4, 0.6, 0.8]:
        for th1 in [0.06, 0.10, 0.14, 0.18]:
            for th2 in [0.22, 0.30, 0.40, 0.55]:
                if th2 <= th1 + 0.03: continue
                ws_t = [lam0, rem * frac, rem * (1.0 - frac)]
                ths = [0.0, th1, th2]
                val, H, w = eval_L_2at(xs, p_test, ws_t, ths)
                fl_corner = lam0 * (1.0 - 2.0 * p_test) - (1.0 - lam0)
                fl = min(fl_corner, float(np.min(val / H)))
                L_fl = max(0.0, -fl) + 1e-7
                for t0 in np.linspace(0.315, 0.355, 17):
                    cs_c = (fl_corner + L_fl) / (1.0 - t0)
                    mask = xs > t0 + 1e-4
                    wt = w[mask] * (xs[mask] - t0) * hx[mask]
                    cs = min(cs_c, float(np.min((val[mask] + L_fl * H[mask]) / wt)))
                    score = cs * (c42 - t0) / L_fl
                    if score > 2.95:
                        best2.append((score, lam0, frac, th1, th2, t0, L_fl, cs))
best2.sort(reverse=True)
print(f"Top 10 2-theta configs at p={p_test}:", flush=True)
for sc, lam0, frac, th1, th2, t0, Lfl, cs in best2[:10]:
    print(f"  score={sc:.4f} | lam0={lam0:.3f}, w1={frac*(1-lam0):.3f}@{th1:.2f}, w2={(1-frac)*(1-lam0):.3f}@{th2:.2f}, t0={t0:.4f} | Lfl={Lfl:.6f}, cs={cs:.5f}", flush=True)
