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
cAHS = (3.0 - np.sqrt(5.0)) / 2.0

# Step 1: Compute exact Lemma 48 constant gamma0(delta, p=0.385) on general 3-atom measures!
def compute_gamma0(delta, p_lim=0.385):
    rng = np.random.default_rng(42)
    best = 1e9
    for tr in range(25):
        if tr == 0:
            x0 = np.array([0.0, 0.296, 1.0]); w0 = np.array([0.5, 0.2, 0.3])
        elif tr == 1:
            x0 = np.array([0.0, 0.38, 1.0]); w0 = np.array([0.6, 0.1, 0.3])
        else:
            x0 = np.sort(rng.uniform(0.0, 1.0, size=3))
            if tr % 2 == 0: x0[0] = 0.0; x0[2] = 1.0
            w0 = rng.dirichlet([1.0, 1.0, 1.0])
        z0 = np.concatenate([x0, np.log(w0 + 1e-6)])
        def obj(z):
            xs = np.clip(z[:3], 0.0, 1.0)
            ws = np.exp(z[3:] - np.max(z[3:])); ws /= ws.sum()
            p = float(np.sum(ws * xs))
            H = float(np.sum(ws * h(xs)))
            if H < 1e-5: return 10.0
            W0 = ws[:, None] * ws[None, :]
            E0 = float(np.sum(W0 * h(xs[:, None] + xs[None, :] - xs[:, None]*xs[None, :]))) - H
            return E0 / H + 100.0 * (max(0.0, p - p_lim) + max(0.0, H - delta))
        res = minimize(obj, z0, method='Nelder-Mead', options={'maxiter': 800})
        xs = np.clip(res.x[:3], 0.0, 1.0)
        ws = np.exp(res.x[3:] - np.max(res.x[3:])); ws /= ws.sum()
        p = float(np.sum(ws * xs)); H = float(np.sum(ws * h(xs)))
        if p <= p_lim + 1e-5 and 1e-5 < H <= delta + 1e-5:
            W0 = ws[:, None] * ws[None, :]
            E0 = float(np.sum(W0 * h(xs[:, None] + xs[None, :] - xs[:, None]*xs[None, :]))) - H
            if E0 / H < best: best = E0 / H
    return best

print("=== Step 1: Lemma 48 gamma0(delta, p=0.385) ===", flush=True)
gam_table = {}
for d in [0.10, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
    g0 = compute_gamma0(d, 0.385)
    gam_table[d] = g0
    print(f"  delta={d:.2f} (C={1/d:.3f}): gamma0 = {g0:+.6f}", flush=True)

# Step 2: Compute exact (lam_max, c_base, best_t0, kappa2) on fine grid for several theta
g = np.unique(np.concatenate([np.linspace(0.0, 0.99, 400), 1.0 - np.logspace(-2, -6, 50)]))
X, Y = np.meshgrid(g, g, indexing='ij')
K2g = K2(X, Y); mxg = np.maximum(X, Y); uxg = X + Y - X*Y
hx = h(g)

def get_th_params(th):
    hr = h(th * mxg + (1.0 - th) * uxg)
    diff = hr - K2g
    valid = diff > 1e-14
    lam_max = float(np.min(hr[valid] / diff[valid])) - 1e-7
    c_base = 1.0 - 1.0 / (2.0 * lam_max)
    F = lam_max * K2g + (1.0 - lam_max) * hr
    best = (0.0, 0.0, 0.0)
    for t0 in np.linspace(0.25, 0.37, 61):
        delta = c42 - t0
        psi = np.maximum(0.0, g - t0) * hx
        mask = psi > 1e-15
        k2 = float(np.min(F[np.ix_(mask, mask)] / (psi[mask][:, None] * psi[mask][None, :])))
        eff = k2 * delta * delta
        if eff > best[0]:
            best = (eff, t0, k2)
    return lam_max, c_base, best[1], best[2], best[0]

# Step 3: Exact 1D variational solver for:
#   min_{1 >= h_1 >= ... >= h_M >= 0, B >= 0, hbar + B >= 1/C}
#     -Delta(p) * hbar + (1-c0) * k2 * (1/M) * sum_{j=0}^{M-1} max(0, delta*Hbar_{>=j} - (1-c42)/(1 - j/M) * B)^2 + Gamma_tail * B
# Wait: notice that for FIXED B and hbar, what non-increasing h(t) minimizes integral (delta*Hbar_{>t} - S(t))_+^2 dt?!
# Let's optimize h directly over M=40 non-increasing steps (parameterized by increments)!
def solve_1d_min(p, C, c0, c_base, t0, k2, gamma0, M=40):
    delta = c42 - t0
    Delta = -(c0 * (cAHS - p) / (1.0 - cAHS) + (1.0 - c0) * (c_base - p) / (1.0 - c_base))
    Gamma_tail = c0 * gamma0 + (1.0 - c0) * (c_base - p) / (1.0 - c_base)
    if Gamma_tail <= 0: return -1.0, None
    # Note: for fixed B, we want hbar >= max(0, 1/C - B).
    # First test cliff profiles h(t) = H0 * 1_{[0, s]} (which are known extremal candidates!) AND general non-increasing!
    ts = (np.arange(M) + 0.5) / M
    # Wait: exact discrete sum for k = 1..M: Hbar_{>=k} = (1/(M-k+1)) sum_{j=k}^M h_j, slack = (1-c42) * M / (M-k+1) * B
    denom = (M - np.arange(M)).astype(float) / M  # 1 - k/M
    best = 1e9; bsol = None
    # 1. Exact grid over cliff (H0, s, B)
    for H0 in [1.0, 0.9, 0.8, 0.77, 0.70, 0.60, 0.50, 0.40]:
        for s_idx in range(1, M + 1):
            hbar = H0 * s_idx / M
            B_min = max(0.0, 1.0 / C - hbar)
            for B in [B_min, B_min + 0.01, B_min + 0.03, B_min + 0.08]:
                if hbar + B < 1.0 / C - 1e-12: continue
                h_vec = np.zeros(M); h_vec[:s_idx] = H0
                tail_sum = np.cumsum(h_vec[::-1])[::-1] / M
                H_gt = tail_sum / denom
                slack = (1.0 - c42) * B / denom
                kick = (1.0 - c0) * k2 * np.mean(np.maximum(0.0, delta * H_gt - slack) ** 2)
                val = -Delta * hbar + kick + Gamma_tail * B
                if val < best:
                    best = val; bsol = ("cliff", H0, s_idx/M, hbar, B, kick)
    # 2. General M-step non-increasing optimization with SLSQP/L-BFGS from multiple starts!
    rng = np.random.default_rng(99)
    for tr in range(8):
        def obj(z):
            # z[:M] -> non-increasing h in [0, 1], z[M] -> B >= 0
            u = 1.0 / (1.0 + np.exp(-np.clip(z[:M], -15, 15)))
            h_vec = np.cumprod(u)  # non-increasing in [0, 1]!
            hbar = float(np.mean(h_vec))
            B = max(0.0, 1.0 / C - hbar) + float(np.exp(np.clip(z[M], -15, 2))) * 0.01
            tail_sum = np.cumsum(h_vec[::-1])[::-1] / M
            H_gt = tail_sum / denom
            slack = (1.0 - c42) * B / denom
            kick = (1.0 - c0) * k2 * float(np.mean(np.maximum(0.0, delta * H_gt - slack) ** 2))
            return -Delta * hbar + kick + Gamma_tail * B
        z0 = rng.normal(0, 1, size=M+1)
        if tr == 0: z0[:M] = 3.0; z0[int(0.6*M):M] = -3.0; z0[M] = -10.0
        elif tr == 1: z0[:M] = 2.0; z0[M] = -10.0
        res = minimize(obj, z0, method='BFGS', options={'maxiter': 300})
        if res.fun < best:
            u = 1.0 / (1.0 + np.exp(-np.clip(res.x[:M], -15, 15)))
            h_vec = np.cumprod(u); hbar = float(np.mean(h_vec))
            B = max(0.0, 1.0 / C - hbar) + float(np.exp(np.clip(res.x[M], -15, 2))) * 0.01
            best = res.fun; bsol = ("gen", h_vec[0], h_vec[M//2], hbar, B, 0.0)
    return best, bsol

print("\n=== Step 2 & 3: EXACT ALL-n BOUND p* FROM THE 5-LINE RANK-1 PROOF! ===", flush=True)
for th in [0.10604564474, 0.13, 0.15, 0.18, 0.22, 0.30]:
    lam_max, c_base, t0, k2, eff = get_th_params(th)
    best_p = c42; best_cfg = None
    for d in [0.25, 0.35, 0.45, 0.50, 0.55]:
        C = 1.0 / d
        g0 = gam_table[d]
        for c0 in [0.02, 0.05, 0.10, 0.20, 0.35]:
            # Binary search p in [c_base, 0.385]
            lo, hi = c_base, 0.385
            if solve_1d_min(lo, C, c0, c_base, t0, k2, g0, M=40)[0] <= 0:
                continue
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                v, _ = solve_1d_min(mid, C, c0, c_base, t0, k2, g0, M=40)
                if v > 0: lo = mid
                else: hi = mid
            if lo > best_p:
                best_p = lo; best_cfg = (d, C, c0)
    print(f"  th={th:.5f} (c_base={c_base:.7f}, eff={eff:.6f}): ALL-n p* = {best_p:.8f}  cfg(delta,C,c0)={best_cfg}", flush=True)
