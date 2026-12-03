import numpy as np
from scipy.optimize import minimize

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

c42 = 0.382885259
th42 = 0.10604564474
lam42 = 1.0 / (2.0 * (1.0 - c42))  # ~ 0.810222

# FIRST TEST: Use ONLY our ALREADY-CERTIFIED 100% RIGOROUS Theorem 42 + Exact indep!
# Remember:
#   (A) Exact indep:  G0(mu) := <h(x+y-xy), mu x mu> - H(mu)  <= 0 (summed over k)
#   (B) Exact Thm42:  G42(mu) := (2*lam42*(1-p) - 1)*H(mu)    = (c42 - p)/(1 - c42) * H(mu)  (valid for ALL J_th >=_L J_0!)
#       Wait: remember Thm 42 ALREADY dropped S_var AND dropped <F, J_th>!
#       Better: for ANY theta, we have <h(r_th), J_th> - H(mu) <= 0 for ALL valid PSD J_th with W0 <=_L J_th <=_L diag(w)!
# Let's check BOTH:
#   System 1 (ULTRA-SIMPLE, 100% elementary):
#     ONLY Exact indep (G0) + ONE single theta = 0.50 (or th42) with general adversarial PSD J_th!
#   System 2 (FULL):
#     Exact indep (G0) + mix(th) for th in [0.106, 0.25, 0.50, 0.75] with general adversarial PSD J_th!

# Vectorized 3-atom exact adversarial PSD J_th solver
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

def eval_combo(xs, ws, ths, weights):
    # weights = [c0, c1, ..., cm] summing to 1, where c0 is indep, cj is mix(ths[j-1])
    hx = h(xs); H = float(np.sum(ws * hx))
    W0 = ws[:, None] * ws[None, :]
    Wd = np.diag(ws)
    X = xs[:, None]; Y = xs[None, :]
    mx = np.maximum(X, Y); ux = X + Y - X*Y
    val = weights[0] * (float(np.sum(W0 * h(ux))) - H)
    # Build valid Js
    A = U.T @ (Wd - W0) @ U
    evals, evecs = np.linalg.eigh(A)
    evals = np.maximum(evals, 0.0)
    Asqrt = evecs @ np.diag(np.sqrt(evals)) @ evecs.T
    UA = U @ Asqrt
    Ds = np.einsum('ia,mab,jb->mij', UA, Bs, UA)
    Js = W0[None, :, :] + Ds
    valid = np.min(Js, axis=(1, 2)) >= -1e-9
    Js = Js[valid]
    for j, th in enumerate(ths):
        R = h(th * mx + (1.0 - th) * ux)
        mval = float(np.min(np.einsum('mij,ij->m', Js, R)))
        val += weights[j + 1] * (mval - H)
    return val, H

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

# Test weights: c0 = 0.80 (indep), c1 = 0.15 (th=0.106), c2 = 0.05 (th=0.50)
# First check Lemma 48 (H_req = 0, H <= delta) for this FIXED linear combination!
ths = [0.10604564474, 0.50]
weights = [0.80, 0.15, 0.05]
p_test = 0.3835

print(f"=== CHECKING FIXED LINEAR COMBINATION weights={weights}, ths={ths} at p={p_test} ===", flush=True)
rng = np.random.default_rng(42)

def min_combo_for_H_Hreq(p_lim, H_target, H_req, ntrials=12, eps_F=0.0):
    best = 1e9; bsol = None
    for tr in range(ntrials):
        if tr == 0:
            x0 = np.array([0.296, 0.385, 1.0])
            w0 = np.array([0.75, 0.13, 0.12])
        elif tr == 1:
            x0 = np.array([0.05, 0.30, 1.0])
            w0 = np.array([0.5, 0.2, 0.3])
        elif tr == 2:
            x0 = np.array([0.0, 0.98, 1.0])
            w0 = np.array([0.62, 0.30, 0.08])
        else:
            x0 = np.sort(rng.uniform(0.0, 1.0, size=3))
            if tr % 2 == 0: x0[2] = 1.0
            w0 = rng.dirichlet([1.0, 1.0, 1.0])
        z0 = np.concatenate([x0, np.log(w0 + 1e-6)])
        def obj(z):
            xs = np.clip(z[:3], 0.0, 1.0)
            ws = np.exp(z[3:] - np.max(z[3:])); ws /= ws.sum()
            p = float(np.sum(ws * xs))
            val, H = eval_combo(xs, ws, ths, weights)
            fv = F_mu(xs, ws, min(H_req, H))
            pen = 50.0 * (max(0.0, p - p_lim) + abs(H - H_target) + max(0.0, -eps_F - fv))
            return val + pen
        res = minimize(obj, z0, method='Nelder-Mead', options={'maxiter': 500})
        xs = np.clip(res.x[:3], 0.0, 1.0)
        ws = np.exp(res.x[3:] - np.max(res.x[3:])); ws /= ws.sum()
        p = float(np.sum(ws * xs))
        val, H = eval_combo(xs, ws, ths, weights)
        fv = F_mu(xs, ws, min(H_req, H))
        if p <= p_lim + 1e-4 and abs(H - H_target) <= 2e-3 and fv >= -eps_F - 1e-4:
            if val < best:
                best = val; bsol = (xs, ws, H, fv)
    return best, bsol

# 1. Check Lemma 48 (H_req = 0) across H in [0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.77, 0.85, 0.92]
print("\n--- Part 1: psi(H, H_req=0) [No Theorem 47 constraint] ---", flush=True)
for H_t in [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.65, 0.77, 0.85, 0.92]:
    v, sol = min_combo_for_H_Hreq(p_test, H_t, 0.0, ntrials=10)
    print(f"  H={H_t:.2f}: min combo = {v:+.6f}  (ratio v/H = {v/H_t:+.6f})", flush=True)

# 2. Check psi(H, H_req) for H in [0.50, 0.65, 0.77, 0.85, 0.92] and H_req in [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]
print("\n--- Part 2: psi(H, H_req) [WITH Theorem 47 F_mu(H_req) >= 0] ---", flush=True)
for H_t in [0.60, 0.77, 0.85, 0.92]:
    row = f"  H={H_t:.2f}:"
    for Hr in [0.05, 0.10, 0.15, 0.20, 0.30, 0.45]:
        if Hr > H_t: continue
        v, _ = min_combo_for_H_Hreq(p_test, H_t, Hr, ntrials=10)
        row += f"  [Hr={Hr:.2f}: {v:+.5f}]"
    print(row, flush=True)
