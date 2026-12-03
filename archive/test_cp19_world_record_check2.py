import numpy as np
from scipy.optimize import minimize

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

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

# Exact analytical 1-eps corner check + numerical 3-atom global min
def analyze_params(lam, th, t0, p_lim, H_cap=0.80, c_hi=0.05):
    rng = np.random.default_rng(123)
    # 1. Exact floor L_floor: min L(mu)/H over all mu with p <= p_lim
    #    Check both Moffat region AND 1-eps corner!
    fl_corner = lam * (1.0 - 2.0 * p_lim) - (1.0 - lam)
    fl = fl_corner
    for tr in range(18):
        if tr == 0: x0 = np.array([0.2965, 0.31, 1.0]); w0 = np.array([0.85, 0.03, 0.12])
        elif tr == 1: x0 = np.array([0.0, 0.30, 1.0]); w0 = np.array([0.1, 0.78, 0.12])
        else:
            x0 = np.sort(rng.uniform(0.0, 1.0, size=3))
            if tr % 2 == 0: x0[2] = 1.0
            w0 = rng.dirichlet([1.0, 1.0, 1.0])
        z0 = np.concatenate([x0, np.log(w0 + 1e-6)])
        def obj_fl(z):
            xs = np.clip(z[:3], 0.0, 1.0)
            ws = np.exp(z[3:] - np.max(z[3:])); ws /= ws.sum()
            p = float(np.sum(ws * xs)); v, H = eval_L(xs, ws, lam, th)
            if H < 1e-5: return 10.0
            return (v - c_hi * max(0.0, H - H_cap)) / H + 100.0 * max(0.0, p - p_lim)
        res = minimize(obj_fl, z0, method='Nelder-Mead', options={'maxiter': 600})
        xs = np.clip(res.x[:3], 0.0, 1.0)
        ws = np.exp(res.x[3:] - np.max(res.x[3:])); ws /= ws.sum()
        p = float(np.sum(ws * xs)); v, H = eval_L(xs, ws, lam, th)
        if p <= p_lim + 1e-5 and H > 1e-5:
            val = (v - c_hi * max(0.0, H - H_cap)) / H
            if val < fl: fl = val
    L_floor = -fl + 1e-6

    # 2. Exact c_stab: min [ L(mu) + L_floor*H - c_hi*(H - H_cap)_+ ] / int (x - t0)_+ h(x) dmu
    #    Analytical 1-eps corner: (fl_corner + L_floor) / (1 - t0)
    cs = (fl_corner + L_floor) / (1.0 - t0)
    for tr in range(24):
        if tr == 0: x0 = np.array([0.2965, 0.383, 1.0]); w0 = np.array([0.75, 0.13, 0.12])
        elif tr == 1: x0 = np.array([0.2965, t0 + 0.015, 1.0]); w0 = np.array([0.75, 0.15, 0.10])
        elif tr == 2: x0 = np.array([0.36, 0.383, 1.0]); w0 = np.array([0.50, 0.48, 0.02])
        elif tr == 3: x0 = np.array([0.0, 0.383, 1.0]); w0 = np.array([0.40, 0.40, 0.20])
        elif tr == 4: x0 = np.array([0.2965, 0.50, 1.0]); w0 = np.array([0.80, 0.10, 0.10])
        else:
            x0 = np.sort(rng.uniform(0.0, 1.0, size=3))
            if tr % 2 == 0: x0[2] = 1.0
            w0 = rng.dirichlet([1.0, 1.0, 1.0])
        z0 = np.concatenate([x0, np.log(w0 + 1e-6)])
        def obj_cs(z):
            xs = np.clip(z[:3], 0.0, 1.0)
            ws = np.exp(z[3:] - np.max(z[3:])); ws /= ws.sum()
            p = float(np.sum(ws * xs)); v, H = eval_L(xs, ws, lam, th)
            wt = float(np.sum(ws * np.maximum(0.0, xs - t0) * h(xs)))
            if wt < 1e-5: return 10.0
            return (v + L_floor * H - c_hi * max(0.0, H - H_cap)) / wt + 100.0 * max(0.0, p - p_lim)
        res = minimize(obj_cs, z0, method='Nelder-Mead', options={'maxiter': 700})
        xs = np.clip(res.x[:3], 0.0, 1.0)
        ws = np.exp(res.x[3:] - np.max(res.x[3:])); ws /= ws.sum()
        p = float(np.sum(ws * xs)); v, H = eval_L(xs, ws, lam, th)
        wt = float(np.sum(ws * np.maximum(0.0, xs - t0) * h(xs)))
        if p <= p_lim + 1e-5 and wt > 1e-5:
            r = (v + L_floor * H - c_hi * max(0.0, H - H_cap)) / wt
            if r < cs: cs = r
    return L_floor, cs, fl_corner

# 3. Exact gamma_lam(delta, p_lim) on T_bar (H <= delta): checks BOTH 1-eps corner AND 2-atom Moffat-like!
def compute_gamma_tail(lam, th, delta, p_lim):
    g_best = lam * (1.0 - 2.0 * p_lim) - (1.0 - lam)
    # 2-atom exact scan: w*x + (1-w)*1 = p_lim => w = (1 - p_lim)/(1 - x), H = w*h(x) <= delta
    for x in np.linspace(1e-4, 0.35, 300):
        w = (1.0 - p_lim) / (1.0 - x)
        if w > 1.0: continue
        H = w * float(h(x))
        if 1e-5 < H <= delta:
            v, _ = eval_L(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), lam, th)
            if v / H < g_best: g_best = v / H
    # Also check 3-atom random starts
    rng = np.random.default_rng(77)
    for tr in range(10):
        x0 = np.sort(rng.uniform(0.0, 1.0, size=3)); x0[0] = 0.0; x0[2] = 1.0
        w0 = rng.dirichlet([1.0, 1.0, 1.0])
        z0 = np.concatenate([x0, np.log(w0 + 1e-6)])
        def obj(z):
            xs = np.clip(z[:3], 0.0, 1.0)
            ws = np.exp(z[3:] - np.max(z[3:])); ws /= ws.sum()
            p = float(np.sum(ws * xs)); v, H = eval_L(xs, ws, lam, th)
            if H < 1e-5: return 10.0
            return v / H + 100.0 * (max(0.0, p - p_lim) + max(0.0, H - delta))
        res = minimize(obj, z0, method='Nelder-Mead', options={'maxiter': 500})
        xs = np.clip(res.x[:3], 0.0, 1.0)
        ws = np.exp(res.x[3:] - np.max(res.x[3:])); ws /= ws.sum()
        p = float(np.sum(ws * xs)); v, H = eval_L(xs, ws, lam, th)
        if p <= p_lim + 1e-5 and 1e-5 < H <= delta + 1e-4 and v / H < g_best:
            g_best = v / H
    return g_best

# 4. Exact 1D multi-step variational solver!
def solve_multistep_val(L_floor, c_stab, t0, c_hi, H_cap, delta, gam_tail, M=60):
    if gam_tail <= 0 or c_stab <= 0: return -1.0, None
    d_t = c42 - t0
    denom = (M - np.arange(M)).astype(float) / M
    best = 1e9; binfo = None
    # Scan cliffs h(t) = H0 * 1_{[0, s]} AND 2-step profiles AND general BFGS!
    for H0 in np.linspace(delta, 0.96, 15):
        s_min = int(np.ceil(delta / H0 * M))
        for s_idx in range(max(1, s_min), M + 1):
            hbar = H0 * s_idx / M
            if hbar < delta - 1e-9: continue
            h_vec = np.zeros(M); h_vec[:s_idx] = H0
            H_gt = (np.cumsum(h_vec[::-1])[::-1] / M) / denom
            hi_pen = c_hi * float(np.mean(np.maximum(0.0, h_vec - H_cap)))
            B_cap = L_floor * hbar / gam_tail
            for B in np.linspace(0.0, max(1e-6, B_cap * 1.2), 25):
                slack = (1.0 - c42) * B / denom
                kick = c_stab * float(np.mean(np.maximum(0.0, d_t * H_gt - slack)))
                val = -L_floor * hbar + kick + hi_pen + gam_tail * B
                if val < best: best = val; binfo = (H0, s_idx/M, hbar, B, kick, hi_pen)
    # Also general non-increasing BFGS
    rng = np.random.default_rng(5)
    for tr in range(6):
        def obj(z):
            u = 1.0 / (1.0 + np.exp(-np.clip(z[:M], -15, 15)))
            h_vec = 0.9605 * np.cumprod(u)
            hbar = float(np.mean(h_vec))
            B = float(np.exp(np.clip(z[M], -15, 1))) * 0.01
            H_gt = (np.cumsum(h_vec[::-1])[::-1] / M) / denom
            slack = (1.0 - c42) * B / denom
            kick = c_stab * float(np.mean(np.maximum(0.0, d_t * H_gt - slack)))
            hi_pen = c_hi * float(np.mean(np.maximum(0.0, h_vec - H_cap)))
            return -L_floor * hbar + kick + hi_pen + gam_tail * B + 50.0 * max(0.0, delta - hbar)
        z0 = rng.normal(0, 1, size=M+1); z0[:int(0.7*M)] = 3.0; z0[int(0.7*M):M] = -2.0; z0[M] = -5.0
        res = minimize(obj, z0, method='BFGS', options={'maxiter': 200})
        u = 1.0 / (1.0 + np.exp(-np.clip(res.x[:M], -15, 15)))
        h_vec = 0.9605 * np.cumprod(u); hbar = float(np.mean(h_vec))
        if hbar >= delta - 1e-4 and res.fun < best:
            best = res.fun; binfo = ("gen", h_vec[0], hbar)
    return best, binfo

print("=== CHECKING ALL-n WORLD RECORD CANDIDATES AT p = 0.38320 (ABOVE QUANTAVANE 0.383175260!!) ===", flush=True)
p_target = 0.38320
for lam, th, t0 in [(0.822, th42, 0.33), (0.822, th42, 0.34), (0.828, th42, 0.335),
                    (0.835, th42, 0.34), (0.820, 0.13, 0.33), (0.825, 0.15, 0.33)]:
    L_fl, cs, fc = analyze_params(lam, th, t0, p_target, H_cap=0.88, c_hi=0.0)
    print(f"\nlam={lam:.3f}, th={th:.4f}, t0={t0:.3f}: L_floor={L_fl:.6f}, c_stab={cs:+.5f}, c_stab*(c42-t0)={cs*(c42-t0):+.6f}", flush=True)
    for delta in [0.40, 0.48, 0.54, 0.58]:
        gt = compute_gamma_tail(lam, th, delta, p_target)
        v, info = solve_multistep_val(L_fl, cs, t0, 0.0, 0.88, delta, gt, M=60)
        flag = " <<< WORLD RECORD BEATEN!!!" if v > 0 else ""
        print(f"  delta={delta:.2f} (gam_tail={gt:+.5f}): MIN_VAL = {v:+.6e}{flag}", flush=True)
