import numpy as np
from scipy.optimize import minimize

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

def K2(x, y):
    return h(x + y - x*y) - (1.0 - y)*h(x) - (1.0 - x)*h(y)

c42 = 0.382885259
th42 = 0.10604564474
lam42 = 1.0 / (2.0 * (1.0 - c42))  # 0.81022185...

# Vectorized 3-atom exact adversarial PSD J solver
U = np.array([[1/np.sqrt(2), 1/np.sqrt(6)],
              [-1/np.sqrt(2), 1/np.sqrt(6)],
              [0.0, -2/np.sqrt(6)]])
Bs = []
for l1 in [0.0, 0.25, 0.5, 0.75, 1.0]:
    for l2 in [0.0, 0.25, 0.5, 0.75, 1.0]:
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

def eval_Q_combo(xs, ws, p_lim, combo):
    # combo = list of (weight, th, lam)
    hx = h(xs); H = float(np.sum(ws * hx))
    X = xs[:, None]; Y = xs[None, :]
    K2m = K2(X, Y); mx = np.maximum(X, Y); ux = X + Y - X*Y
    Js = valid_Js(ws)
    tot = 0.0
    for w, th, lam in combo:
        F = lam * K2m + (1.0 - lam) * h(th * mx + (1.0 - th) * ux)
        mval = float(np.min(np.einsum('mij,ij->m', Js, F)))
        tot += w * ((2.0 * lam * (1.0 - p_lim) - 1.0) * H + mval)
    return tot, H

def F_mu(xs, ws, H_req):
    idx = np.argsort(-xs)
    rem = H_req; val = 0.0
    for i in idx:
        cap = ws[i] * float(h(xs[i]))
        take = min(rem, cap)
        val += (xs[i] - c42) * take
        rem -= take
        if rem <= 1e-15: break
    return val

rng = np.random.default_rng(7)

def min_Q(p_lim, H_target, H_req, slack, combo, ntrials=14):
    best = 1e9; bsol = None
    for tr in range(ntrials):
        if tr == 0:
            x0 = np.array([0.296, 0.385, 1.0]); w0 = np.array([0.75, 0.13, 0.12])
        elif tr == 1:
            x0 = np.array([0.05, 0.30, 1.0]); w0 = np.array([0.5, 0.2, 0.3])
        elif tr == 2:
            x0 = np.array([0.26, 0.43, 1.0]); w0 = np.array([0.6, 0.3, 0.1])
        else:
            x0 = np.sort(rng.uniform(0.0, 1.0, size=3))
            if tr % 2 == 0: x0[2] = 1.0
            w0 = rng.dirichlet([1.0, 1.0, 1.0])
        z0 = np.concatenate([x0, np.log(w0 + 1e-6)])
        def obj(z):
            xs = np.clip(z[:3], 0.0, 1.0)
            ws = np.exp(z[3:] - np.max(z[3:])); ws /= ws.sum()
            p = float(np.sum(ws * xs))
            q, H = eval_Q_combo(xs, ws, p_lim, combo)
            fv = F_mu(xs, ws, min(H_req, H))
            pen = 20.0 * (max(0.0, p - p_lim) + abs(H - H_target) + max(0.0, -slack - fv))
            return q + pen
        res = minimize(obj, z0, method='Nelder-Mead', options={'maxiter': 600})
        xs = np.clip(res.x[:3], 0.0, 1.0)
        ws = np.exp(res.x[3:] - np.max(res.x[3:])); ws /= ws.sum()
        p = float(np.sum(ws * xs))
        q, H = eval_Q_combo(xs, ws, p_lim, combo)
        fv = F_mu(xs, ws, min(H_req, H))
        if p <= p_lim + 2e-4 and abs(H - H_target) <= 3e-3 and fv >= -slack - 2e-4:
            if q < best:
                best = q; bsol = (xs, ws, H, fv)
    return best, bsol

combos = [
    ("SINGLE (th42, lam42)", [(1.0, th42, lam42)]),
    ("2-PAIR: 0.75*(th42,lam42) + 0.25*(0.50, 0.801)", [(0.75, th42, lam42), (0.25, 0.50, 0.801056)]),
]

p_test = 0.38340
for name, combo in combos:
    print(f"\n================ {name} at p = {p_test} ================", flush=True)
    print("  [A] Low-H / No-Thm47 scan (H_req = 0, slack = 10):", flush=True)
    for Ht in [0.10, 0.30, 0.50, 0.60, 0.65, 0.70, 0.77, 0.85, 0.92]:
        v, sol = min_Q(p_test, Ht, 0.0, 10.0, combo, ntrials=10)
        print(f"    H={Ht:.2f}: min Q = {v:+.6f}  (Q/H = {v/Ht:+.6f})", flush=True)
    print("  [B] Moffat H=0.77 across alpha = H_req/H (slack = 0):", flush=True)
    for alpha in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]:
        v, sol = min_Q(p_test, 0.77, alpha * 0.77, 0.0, combo, ntrials=12)
        print(f"    alpha={alpha:.2f}: min Q = {v:+.6f}", flush=True)
