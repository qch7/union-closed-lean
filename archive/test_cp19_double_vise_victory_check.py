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
th42 = 0.10604564474
lam42 = 1.0 / (2.0 * (1.0 - c42))

def F_mat(xs, th, lam):
    X = xs[:, None]; Y = xs[None, :]
    mx = np.maximum(X, Y); ux = X + Y - X*Y
    return lam * K2(X, Y) + (1.0 - lam) * h(th * mx + (1.0 - th) * ux)

def F_mu(xs, ws, H_req):
    idx = np.argsort(-xs); rem = H_req; val = 0.0
    for i in idx:
        cap = ws[i] * float(h(xs[i]))
        take = min(rem, cap)
        val += (xs[i] - c42) * take
        rem -= take
        if rem <= 1e-15: break
    return val

# FIRST: Compute EXACT 4-atom CP-SDP lower bound on Q_{th, lam, p}(mu) as a function of (H, H_req, S)
# for lam slightly below lam42 (say lam = 0.78, 0.80, 0.805, 0.81022) AND check whether low-H measures
# are ALREADY strictly positive under Q_{th, lam, p} ITSELF (so we might need ZERO or tiny c0)!!

def min_Q_4atom(p_lim, th, lam, H_target, H_req, S, ntrials=10):
    best = 1e9; bsol = None
    rng = np.random.default_rng(17 + int(H_target*100) + int(H_req*1000))
    for tr in range(ntrials):
        if tr == 0:
            xs0 = np.array([0.0, 0.3095, 0.383, 1.0])
            R0 = np.array([0.1, 0.45, 0.45])
            V0 = np.array([[0.9, 0.05, 0.02, 0.03], [0.02, 0.94, 0.02, 0.02], [0.02, 0.02, 0.80, 0.16]])
        elif tr == 1:
            xs0 = np.array([0.0, 0.2965, 0.50, 1.0])
            R0 = np.array([0.05, 0.80, 0.15])
            V0 = np.array([[0.9, 0.05, 0.02, 0.03], [0.02, 0.85, 0.03, 0.10], [0.02, 0.02, 0.40, 0.56]])
        elif tr == 2:
            # Independent J = W0 start
            xs0 = np.array([0.0, 0.2965, 0.40, 1.0])
            R0 = np.array([0.98, 0.01, 0.01])
            V0 = np.array([[0.05, 0.75, 0.08, 0.12], [0.25, 0.25, 0.25, 0.25], [0.25, 0.25, 0.25, 0.25]])
        else:
            xs0 = np.array([0.0, rng.uniform(0.15, 0.38), rng.uniform(0.38, 0.95), 1.0])
            R0 = rng.dirichlet([1.0, 2.0, 1.5])
            V0 = np.array([rng.dirichlet([1.0]*4) for _ in range(3)])
        z0 = np.concatenate([[xs0[1], xs0[2]], np.log(R0+1e-4), np.log(V0.ravel()+1e-4)])
        def decode(z):
            xs = np.array([0.0, np.clip(z[0], 0.0, 1.0), np.clip(z[1], 0.0, 1.0), 1.0])
            r = np.exp(z[2:5] - np.max(z[2:5])); r /= r.sum()
            lv = z[5:].reshape(3, 4); lv -= np.max(lv, axis=1, keepdims=True)
            V = np.exp(lv); V /= V.sum(axis=1, keepdims=True)
            return xs, r @ V, (V.T * r) @ V
        def obj(z):
            xs, ws, J = decode(z)
            p = float(np.sum(ws * xs)); H = float(np.sum(ws * h(xs)))
            q = (2.0 * lam * (1.0 - p_lim) - 1.0) * H + float(np.sum(J * F_mat(xs, th, lam)))
            fv = F_mu(xs, ws, min(H_req, H))
            pen = 40.0 * (max(0.0, p - p_lim) + abs(H - H_target) + max(0.0, -S - fv))
            return q + pen
        res = minimize(obj, z0, method='Nelder-Mead', options={'maxiter': 1200})
        xs, ws, J = decode(res.x)
        p = float(np.sum(ws * xs)); H = float(np.sum(ws * h(xs)))
        q = (2.0 * lam * (1.0 - p_lim) - 1.0) * H + float(np.sum(J * F_mat(xs, th, lam)))
        fv = F_mu(xs, ws, min(H_req, H))
        if p <= p_lim + 2e-4 and abs(H - H_target) <= 3e-3 and fv >= -S - 2e-4:
            if q < best: best = q; bsol = (xs, ws, H, fv)
    return best, bsol

p_test = 0.38340
for th, lam in [(th42, lam42), (th42, 0.800), (th42, 0.780), (0.20, 0.780)]:
    print(f"\n=== 4-ATOM EXACT CP-SDP Q(th={th:.5f}, lam={lam:.5f}) AT p = {p_test} ===", flush=True)
    # Check H=0.77 across alpha = [0, 0.2, 0.4, 0.5, 0.7, 1.0] (S=0) AND H=0.30, 0.50 (S=10)
    for Ht, alpha, S in [(0.30, 0.0, 10.0), (0.50, 0.0, 10.0),
                         (0.77, 0.0, 0.0), (0.77, 0.2, 0.0), (0.77, 0.4, 0.0),
                         (0.77, 0.5, 0.0), (0.77, 0.7, 0.0), (0.77, 1.0, 0.0)]:
        v, sol = min_Q_4atom(p_test, th, lam, Ht, alpha*Ht, S, ntrials=10)
        print(f"  H={Ht:.2f}, alpha={alpha:.1f}, S={S:.1f}: min Q = {v:+.6f}", flush=True)
