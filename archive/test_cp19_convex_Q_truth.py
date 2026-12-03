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

# By SDP duality, for ANY measure mu (discrete support xs, weights ws),
#   sup_{P >= 0, N <= 0, phi : P+N+phi(x)+phi(y) <= F} (<P, mu x mu> + <N, diag(mu)> + 2<phi, mu>)
# equals EXACTLY:
#   inf_{mu x mu <=_L J <=_L diag(mu), J >= 0, J 1 = mu} <F, J> !!
# Wait: EVEN BETTER! For ANY mu (even an average mu_bar = E[mu_k(pi)]),
# because Q(mu) = (2*lam*(1-p)-1)*H(mu) + <P, mu x mu> + <N, diag(mu)> + 2<phi, mu> is CONVEX in mu,
# if for EVERY single mu_bar with p(mu_bar) <= p and F_{mu_bar}(alpha * H) >= 0 there exists a (theta, lam)
# such that inf_{J valid for mu_bar} [(2*lam*(1-p)-1)*H + <F_{th,lam}, J>] > 0,
# THEN by minimax / Hahn-Banach, a FINITE collection of (th, lam, P, N, phi) certifies ALL mixtures AUTOMATICALLY!!

# Vectorized 3-atom exact adversarial PSD J solver
U = np.array([[1/np.sqrt(2), 1/np.sqrt(6)],
              [-1/np.sqrt(2), 1/np.sqrt(6)],
              [0.0, -2/np.sqrt(6)]])
Bs = []
for l1 in [0.0, 0.25, 0.5, 0.75, 1.0]:
    for l2 in [0.0, 0.25, 0.5, 0.75, 1.0]:
        for phi in np.linspace(0, np.pi, 19):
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
    Js = Js[np.min(Js, axis=(1, 2)) >= -1e-9]
    return Js

# Test pairs (theta, lam) for Q_{th, lam, p}(mu) := (2*lam*(1-p) - 1)*H + min_J <lam*K2 + (1-lam)*h(r_th), J>
# Notice: for lam = 0, it's pure mix(th); for lam = 0.81, it's Thm42-like; for lam = 1, it's K2 on diag.
pairs = [
    (0.02, 0.0), (0.05, 0.0), (0.10604564474, 0.0), (0.25, 0.0), (0.50, 0.0), (0.80, 0.0),
    (0.02, 0.805), (0.10604564474, 0.8102218), (0.25, 0.808767), (0.50, 0.801056),
    (0.10604564474, 0.50), (0.50, 0.50), (0.10604564474, 0.90), (0.10604564474, 0.98),
]

def max_Q_val(xs, ws, p_lim, use_exact_indep=False):
    hx = h(xs); H = float(np.sum(ws * hx))
    X = xs[:, None]; Y = xs[None, :]
    K2m = K2(X, Y); mx = np.maximum(X, Y); ux = X + Y - X*Y
    Js = valid_Js(ws)
    best = -1e9
    if use_exact_indep:
        W0 = ws[:, None] * ws[None, :]
        e0 = float(np.sum(W0 * h(ux))) - H
        if e0 > best: best = e0
    for th, lam in pairs:
        F = lam * K2m + (1.0 - lam) * h(th * mx + (1.0 - th) * ux)
        mval = float(np.min(np.einsum('mij,ij->m', Js, F)))
        q = (2.0 * lam * (1.0 - p_lim) - 1.0) * H + mval
        if q > best: best = q
    return best, H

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

rng = np.random.default_rng(123)
for mode_name, use_indep in [("PURE CONVEX Q_{th,lam,p} (ZERO MIXTURE GAP!)", False),
                             ("CONVEX Q + EXACT INDEP (non-convex)", True)]:
    print(f"\n=== {mode_name} ===", flush=True)
    for alpha in [1.0, 0.5, 0.3, 0.2, 0.1]:
        bp = 1.0; bsol = None
        for tr in range(40):
            if tr == 0:
                x0 = np.array([0.296, 0.385, 1.0]); w0 = np.array([0.75, 0.13, 0.12])
            elif tr == 1:
                x0 = np.array([0.33, 0.37, 1.0]); w0 = np.array([0.65, 0.25, 0.10])
            else:
                x0 = np.sort(rng.uniform(0.0, 1.0, size=3))
                if tr % 2 == 0: x0[2] = 1.0
                w0 = rng.dirichlet([1.0, 1.0, 1.0])
            z0 = np.concatenate([x0, np.log(w0 + 1e-6)])
            def obj(z):
                xs = np.clip(z[:3], 0.0, 1.0)
                ws = np.exp(z[3:] - np.max(z[3:])); ws /= ws.sum()
                p = float(np.sum(ws * xs))
                q, H = max_Q_val(xs, ws, p, use_exact_indep=use_indep)
                fv = F_mu(xs, ws, alpha * H)
                pen = 100.0 * (max(0.0, q) + max(0.0, -fv) + max(0.0, 0.05 - H))
                return p + pen
            res = minimize(obj, z0, method='Nelder-Mead', options={'maxiter': 1000})
            xs = np.clip(res.x[:3], 0.0, 1.0)
            ws = np.exp(res.x[3:] - np.max(res.x[3:])); ws /= ws.sum()
            p = float(np.sum(ws * xs))
            q, H = max_Q_val(xs, ws, p, use_exact_indep=use_indep)
            fv = F_mu(xs, ws, alpha * H)
            if q <= 1e-5 and fv >= -1e-5 and H >= 0.04 and p < bp:
                bp = p; bsol = (xs, ws, H, q, fv)
        if bsol:
            xs, ws, H, q, fv = bsol
            atoms = [(round(x, 4), round(w, 4)) for x, w in sorted(zip(xs, ws)) if w > 1e-3]
            print(f"  alpha={alpha:.2f}: min p = {bp:.8f}  (H={H:.4f})  atoms={atoms}", flush=True)
