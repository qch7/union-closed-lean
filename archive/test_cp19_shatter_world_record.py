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

# Step 1: First inspect the exact curve min_{p<=p_lim, H(mu)=H} L(mu) as a function of H for lam=0.825, th=0.106!
# WAIT A SECOND!! Remember: H_k = E_{pi_T}[H(mu_k(pi_T))]!
# So ANY CONVEX function psi_H(H) with L(mu) >= psi_H(H(mu)) + c_stab * int (x - t0)_+ h(x) dmu(x)
# transfers AUTOMATICALLY by Jensen over pi_T!!
# Let's see the EXACT shape of L(mu) vs H(mu) at p = 0.38320!
p_lim = 0.38320
print(f"=== Step 1: EXACT UNRELAXED CEILING c_unrel(lam, th) AND L_floor AT p = {p_lim} ===", flush=True)
rng = np.random.default_rng(7)
for lam, th in [(0.815, 0.08), (0.818, 0.106), (0.822, 0.106), (0.825, 0.106),
                (0.830, 0.106), (0.835, 0.106), (0.820, 0.15), (0.825, 0.20), (0.830, 0.25)]:
    # Check 2-atom exact scan + 3-atom starts
    fl = lam * (1.0 - 2.0 * p_lim) - (1.0 - lam)
    for x in np.linspace(0.20, 0.38, 120):
        w = (1.0 - p_lim) / (1.0 - x)
        if 0 < w <= 1.0:
            v, H = eval_L(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), lam, th)
            if v / H < fl: fl = v / H
    # Check 3-atom starts
    for tr in range(12):
        x0 = np.array([0.0, 0.2965, 1.0]) if tr == 0 else np.sort(rng.uniform(0, 1, 3))
        if tr % 2 == 1: x0[2] = 1.0
        w0 = np.array([0.05, 0.83, 0.12]) if tr == 0 else rng.dirichlet([1.0, 1.0, 1.0])
        z0 = np.concatenate([x0, np.log(w0 + 1e-6)])
        def obj(z):
            xs = np.clip(z[:3], 0.0, 1.0)
            ws = np.exp(z[3:] - np.max(z[3:])); ws /= ws.sum()
            p = float(np.sum(ws * xs)); v, H = eval_L(xs, ws, lam, th)
            if H < 1e-5: return 10.0
            return v / H + 100.0 * max(0.0, p - p_lim)
        res = minimize(obj, z0, method='Nelder-Mead', options={'maxiter': 500})
        xs = np.clip(res.x[:3], 0.0, 1.0)
        ws = np.exp(res.x[3:] - np.max(res.x[3:])); ws /= ws.sum()
        p = float(np.sum(ws * xs)); v, H = eval_L(xs, ws, lam, th)
        if p <= p_lim + 1e-5 and H > 1e-5 and v / H < fl: fl = v / H
    c_equiv = p_lim + fl * (1.0 - p_lim)
    print(f"  lam={lam:.3f}, th={th:.3f}: L_floor={-fl:.6f} (c_equiv ~ {c_equiv:.6f}), 1-eps corner={lam*(1-2*p_lim)-(1-lam):+.5f}", flush=True)
