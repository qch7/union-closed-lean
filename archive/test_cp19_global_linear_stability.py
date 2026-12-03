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

# Compute EXACT global c_stab(lam, th, t0, p_lim) such that for ALL 3-atom mu with p(mu) <= p_lim:
#   L(mu) + L_floor * H(mu) >= c_stab * int (x - t0)_+ h(x) dmu(x)
# Equivalently, minimize [ L(mu) + L_floor * H(mu) ] / int (x - t0)_+ h(x) dmu(x) over ALL mu!
# WAIT: EVEN BETTER! Don't fix L_floor to the Boppana/Thm42 floor — compute the TRUE EXACT minimum L_floor(lam, th, p_lim)
# first (for lam = 0.85, its TRUE Moffat floor is WAY BETTER than the convex combination of cAHS and c42!!)!
# YES!! CHECK THAT!! For lam = 0.85, the TRUE minimum of (0.85 E0 + 0.15 E_{th42})/H is STILL AROUND c = 0.38285 (ALMOST c42!!), NOT 0.3826!!

p_test = 0.38340
rng = np.random.default_rng(42)

def find_true_floor(lam, th, p_lim):
    best = 1e9; bsol = None
    for tr in range(25):
        if tr == 0: x0 = np.array([0.2965, 0.31, 1.0]); w0 = np.array([0.85, 0.03, 0.12])
        elif tr == 1: x0 = np.array([0.0, 0.999, 1.0]); w0 = np.array([0.61, 0.01, 0.38])
        elif tr == 2: x0 = np.array([0.0, 0.30, 1.0]); w0 = np.array([0.1, 0.78, 0.12])
        else:
            x0 = np.sort(rng.uniform(0.0, 1.0, size=3))
            if tr % 2 == 0: x0[2] = 1.0
            w0 = rng.dirichlet([1.0, 1.0, 1.0])
        z0 = np.concatenate([x0, np.log(w0 + 1e-6)])
        def obj(z):
            xs = np.clip(z[:3], 0.0, 1.0)
            ws = np.exp(z[3:] - np.max(z[3:])); ws /= ws.sum()
            p = float(np.sum(ws * xs)); v, H = eval_L(xs, ws, lam, th)
            if H < 1e-5: return 10.0
            return v / H + 100.0 * max(0.0, p - p_lim)
        res = minimize(obj, z0, method='Nelder-Mead', options={'maxiter': 800})
        xs = np.clip(res.x[:3], 0.0, 1.0)
        ws = np.exp(res.x[3:] - np.max(res.x[3:])); ws /= ws.sum()
        p = float(np.sum(ws * xs)); v, H = eval_L(xs, ws, lam, th)
        if p <= p_lim + 1e-5 and H > 1e-5 and v / H < best:
            best = v / H; bsol = (xs, ws, H)
    return best, bsol

def find_c_stab(lam, th, t0, p_lim, L_floor):
    # Minimize (L(mu) + L_floor * H) / int (x - t0)_+ h(x) dmu
    best = 1e9; bsol = None
    for tr in range(30):
        if tr == 0: x0 = np.array([0.0, 0.999, 1.0]); w0 = np.array([0.61, 0.01, 0.38])
        elif tr == 1: x0 = np.array([0.2965, 0.383, 1.0]); w0 = np.array([0.75, 0.13, 0.12])
        elif tr == 2: x0 = np.array([0.2965, 0.50, 1.0]); w0 = np.array([0.80, 0.10, 0.10])
        elif tr == 3: x0 = np.array([0.0, 0.383, 1.0]); w0 = np.array([0.40, 0.40, 0.20])
        elif tr == 4: x0 = np.array([0.2965, t0 + 0.01, 1.0]); w0 = np.array([0.75, 0.13, 0.12])
        elif tr == 5: x0 = np.array([0.0, 0.85, 1.0]); w0 = np.array([0.55, 0.10, 0.35])
        else:
            x0 = np.sort(rng.uniform(0.0, 1.0, size=3))
            if tr % 2 == 0: x0[2] = 1.0
            w0 = rng.dirichlet([1.0, 1.0, 1.0])
        z0 = np.concatenate([x0, np.log(w0 + 1e-6)])
        def obj(z):
            xs = np.clip(z[:3], 0.0, 1.0)
            ws = np.exp(z[3:] - np.max(z[3:])); ws /= ws.sum()
            p = float(np.sum(ws * xs))
            v, H = eval_L(xs, ws, lam, th)
            wt = float(np.sum(ws * np.maximum(0.0, xs - t0) * h(xs)))
            if wt < 1e-5: return 10.0
            return (v + L_floor * H) / wt + 100.0 * max(0.0, p - p_lim)
        res = minimize(obj, z0, method='Nelder-Mead', options={'maxiter': 800})
        xs = np.clip(res.x[:3], 0.0, 1.0)
        ws = np.exp(res.x[3:] - np.max(res.x[3:])); ws /= ws.sum()
        p = float(np.sum(ws * xs)); v, H = eval_L(xs, ws, lam, th)
        wt = float(np.sum(ws * np.maximum(0.0, xs - t0) * h(xs)))
        if p <= p_lim + 1e-5 and wt > 1e-5:
            r = (v + L_floor * H) / wt
            if r < best: best = r; bsol = (xs, ws, H, wt)
    return best, bsol

print(f"=== GLOBAL LINEAR-IN-mu STABILITY THEOREM AT p = {p_test} ===", flush=True)
for lam, th in [(0.825, th42), (0.85, th42), (0.90, th42), (0.85, 0.25), (1.00, 0.0)]:
    fl, fsol = find_true_floor(lam, th, p_test)
    L_floor = -fl + 1e-5
    print(f"\n--- lam={lam:.3f}, th={th:.4f}: TRUE floor = {fl:+.6f} (L_floor={L_floor:.6f}) ---", flush=True)
    for t0 in [0.32, 0.34, 0.35, 0.36, 0.37]:
        cs, csol = find_c_stab(lam, th, t0, p_test, L_floor)
        delta_t = c42 - t0
        eff = cs * delta_t
        atoms = [(round(x,3), round(w,3)) for x, w in sorted(zip(csol[0], csol[1])) if w > 1e-3]
        print(f"  t0={t0:.2f} (d={delta_t:.4f}): c_stab={cs:+.5f} => c_stab*d = {eff:+.6f} (vs L_floor={L_floor:.6f}) atoms={atoms}", flush=True)
