import numpy as np
from scipy.optimize import minimize

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

c42 = 0.382885259
cAHS = (3.0 - np.sqrt(5.0)) / 2.0
th42 = 0.10604564474
lam42 = 1.0 / (2.0 * (1.0 - c42))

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

def eval_L(xs, ws, lam):
    # Exact lam * E0(mu) + (1 - lam) * min_J E_{th42}(mu, J)
    hx = h(xs); H = float(np.sum(ws * hx))
    W0 = ws[:, None] * ws[None, :]
    X = xs[:, None]; Y = xs[None, :]
    ux = X + Y - X*Y; mx = np.maximum(X, Y)
    E0 = float(np.sum(W0 * h(ux))) - H
    if lam >= 1.0 - 1e-12:
        return E0, H
    Js = valid_Js(ws)
    R = h(th42 * mx + (1.0 - th42) * ux)
    Eth = float(np.min(np.einsum('mij,ij->m', Js, R))) - H
    return lam * E0 + (1.0 - lam) * Eth, H

p_test = 0.38340
loss_42 = (p_test - c42) / (1.0 - c42)
loss_AHS = (p_test - cAHS) / (1.0 - cAHS)

print(f"=== JOINT TAIL BOUND B / hbar AT p = {p_test} ===", flush=True)
rng = np.random.default_rng(7)
for delta in [0.20, 0.30, 0.40, 0.50, 0.55]:
    print(f"\n--- delta = {delta:.2f} ---", flush=True)
    for alpha in [0.05, 0.12, 0.25, 0.50, 1.00]:
        lam = (1.0 - alpha) * lam42 + alpha * 1.0
        loss_T = (1.0 - alpha) * loss_42 + alpha * loss_AHS
        best = 1e9; bsol = None
        for tr in range(20):
            if tr == 0: x0 = np.array([0.0, 0.999, 1.0]); w0 = np.array([0.61, 0.01, 0.38])
            elif tr == 1: x0 = np.array([0.0, 0.30, 1.0]); w0 = np.array([0.45, 0.35, 0.20])
            elif tr == 2: x0 = np.array([0.0, 0.50, 1.0]); w0 = np.array([0.45, 0.35, 0.20])
            elif tr == 3: x0 = np.array([0.0, 0.85, 1.0]); w0 = np.array([0.55, 0.25, 0.20])
            else:
                x0 = np.sort(rng.uniform(0.0, 1.0, size=3))
                if tr % 2 == 0: x0[0] = 0.0; x0[2] = 1.0
                w0 = rng.dirichlet([1.0, 1.0, 1.0])
            z0 = np.concatenate([x0, np.log(w0 + 1e-6)])
            def obj(z):
                xs = np.clip(z[:3], 0.0, 1.0)
                ws = np.exp(z[3:] - np.max(z[3:])); ws /= ws.sum()
                p = float(np.sum(ws * xs))
                v, H = eval_L(xs, ws, lam)
                if H < 1e-5: return 10.0
                return v / H + 100.0 * (max(0.0, p - p_test) + max(0.0, H - delta))
            res = minimize(obj, z0, method='Nelder-Mead', options={'maxiter': 700})
            xs = np.clip(res.x[:3], 0.0, 1.0)
            ws = np.exp(res.x[3:] - np.max(res.x[3:])); ws /= ws.sum()
            p = float(np.sum(ws * xs)); v, H = eval_L(xs, ws, lam)
            if p <= p_test + 1e-4 and 1e-5 < H <= delta + 1e-4 and v / H < best:
                best = v / H; bsol = (xs, ws, H)
        rho = loss_T / best if best > 0 else 999.0
        slack_ratio = (1.0 - c42) * rho
        atoms = [(round(x,3), round(w,3)) for x, w in sorted(zip(bsol[0], bsol[1])) if w > 1e-3]
        print(f"  alpha={alpha:.2f} (lam={lam:.4f}): loss_T={loss_T:.6f}, gam={best:+.6f} => B/hbar <= {rho:.4f}, (1-c42)B/hbar <= {slack_ratio:.4f}  atoms={atoms}", flush=True)
