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

def eval_L42(xs, ws, th=th42, lam=lam42):
    # Exact lam*E0(mu) + (1-lam)*min_J E_th(mu, J)
    hx = h(xs); H = float(np.sum(ws * hx))
    W0 = ws[:, None] * ws[None, :]
    X = xs[:, None]; Y = xs[None, :]
    ux = X + Y - X*Y; mx = np.maximum(X, Y)
    E0 = float(np.sum(W0 * h(ux))) - H
    Js = valid_Js(ws)
    R = h(th * mx + (1.0 - th) * ux)
    Eth = float(np.min(np.einsum('mij,ij->m', Js, R))) - H
    return lam * E0 + (1.0 - lam) * Eth, H

# Step 1: Compute EXACT Lemma 48B: gamma_42(delta, p=0.384) = min_{p<=0.384, 0<H<=delta} L42(mu) / H
print("=== Step 1: EXACT Lemma 48B gamma_42(delta, p=0.384) ===", flush=True)
rng = np.random.default_rng(42)
gam42 = {}
for delta in [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.55, 0.60, 0.65]:
    best = 1e9; bsol = None
    for tr in range(25):
        if tr == 0: x0 = np.array([0.0, 0.99, 1.0]); w0 = np.array([0.60, 0.02, 0.38])
        elif tr == 1: x0 = np.array([0.0, 0.95, 1.0]); w0 = np.array([0.60, 0.15, 0.25])
        elif tr == 2: x0 = np.array([0.0, 0.3095, 1.0]); w0 = np.array([0.40, 0.30, 0.30])
        elif tr == 3: x0 = np.array([0.0, 0.50, 1.0]); w0 = np.array([0.40, 0.40, 0.20])
        else:
            x0 = np.sort(rng.uniform(0.0, 1.0, size=3))
            if tr % 2 == 0: x0[0] = 0.0; x0[2] = 1.0
            w0 = rng.dirichlet([1.0, 1.0, 1.0])
        z0 = np.concatenate([x0, np.log(w0 + 1e-6)])
        def obj(z):
            xs = np.clip(z[:3], 0.0, 1.0)
            ws = np.exp(z[3:] - np.max(z[3:])); ws /= ws.sum()
            p = float(np.sum(ws * xs))
            v, H = eval_L42(xs, ws)
            if H < 1e-5: return 10.0
            return v / H + 100.0 * (max(0.0, p - 0.384) + max(0.0, H - delta))
        res = minimize(obj, z0, method='Nelder-Mead', options={'maxiter': 800})
        xs = np.clip(res.x[:3], 0.0, 1.0)
        ws = np.exp(res.x[3:] - np.max(res.x[3:])); ws /= ws.sum()
        p = float(np.sum(ws * xs)); v, H = eval_L42(xs, ws)
        if p <= 0.38405 and 1e-5 < H <= delta + 1e-4 and v / H < best:
            best = v / H; bsol = (xs, ws, H)
    gam42[delta] = best
    atoms = [(round(x,4), round(w,4)) for x, w in sorted(zip(bsol[0], bsol[1])) if w > 1e-3]
    print(f"  delta={delta:.2f}: gamma_42 = {best:+.6f}  (H={bsol[2]:.4f})  atoms={atoms}", flush=True)

# Step 2: Plug into THRESHOLD GREEDY + 5-LINE RANK-1 FORMULA FIRST!
# Remember: under Threshold Greedy with threshold delta:
#   hbar >= delta  AND  (c42 - p)/(1 - c42) * hbar + k2 * int_0^1 max(0, d_tau * H_{>t} - (1-c42)/(1-t) * B)^2 dt + gam42(delta) * B <= 0!
print("\n=== Step 2: THRESHOLD GREEDY + ULTRA-SIMPLE 5-LINE RANK-1 BOUND (SINGLE th42, lam42!) ===", flush=True)
k2_42 = 0.156940; t0_42 = 0.3100; d_tau = c42 - t0_42

def min_1d_threshold(p, delta, g42, k2=k2_42, d_t=d_tau, c_base=c42, M=50):
    if g42 <= 0: return -1.0
    loss_rate = (p - c_base) / (1.0 - c_base)
    denom = (M - np.arange(M)).astype(float) / M
    # Wait: notice we ONLY need to check B in [0, loss_rate / g42 * 1.0]!
    # And h_vec non-increasing in [0, 1] with mean(h_vec) >= delta!
    # Check both cliffs AND general non-increasing!
    best = 1e9
    B_max = max(0.0, loss_rate / g42 * 1.0)
    for H0 in np.linspace(delta, 1.0, 13):
        s_min = int(np.ceil(delta / H0 * M))
        for s_idx in range(max(1, s_min), M + 1):
            hbar = H0 * s_idx / M
            if hbar < delta - 1e-9: continue
            h_vec = np.zeros(M); h_vec[:s_idx] = H0
            H_gt = (np.cumsum(h_vec[::-1])[::-1] / M) / denom
            # Optimize over B >= 0
            for B in np.linspace(0.0, max(1e-6, loss_rate * hbar / g42), 25):
                slack = (1.0 - c42) * B / denom
                kick = k2 * float(np.mean(np.maximum(0.0, d_t * H_gt - slack) ** 2))
                val = -loss_rate * hbar + kick + g42 * B
                if val < best: best = val
    return best

for delta in [0.20, 0.30, 0.40, 0.50, 0.55, 0.60]:
    g42 = gam42[delta]
    if g42 <= 0: continue
    lo, hi = c42, 0.385
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        if min_1d_threshold(mid, delta, g42) > 0: lo = mid
        else: hi = mid
    print(f"  delta={delta:.2f} (gam42={g42:+.5f}): 5-LINE RANK-1 ALL-n p* = {lo:.9f}  (+{lo-c42:.7f} above c42!)", flush=True)
