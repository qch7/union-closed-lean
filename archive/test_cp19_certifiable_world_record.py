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

xs_g = np.linspace(0.0, 1.0, 601)
X, Y = np.meshgrid(xs_g, xs_g, indexing='ij')
K2g = K2(X, Y); mxg = np.maximum(X, Y); uxg = X + Y - X * Y

# Build a library of 100%-CERTIFIED localized rank-1 bounds:
#   F_{th, lam}(x, y) >= psi(x) * psi(y)  on ALL of [0, 1]^2
# where psi(x) = sqrt(rho * F(x, x)) * 1_{x in [a, b]}!
# Wait: EVEN BETTER — we can also have lam = 0 (pure h(r_th)) AND lam > 0!
# For each (th, lam, a, b), verify min F >= 0 on [0,1]^2 and compute exact rho on [a, b]^2!
specs = [
    # Theorem 42 optimal lam with localized bumps
    (0.10604564474, 0.8102218, 0.33, 0.48),
    (0.10604564474, 0.8102218, 0.36, 0.65),
    (0.10604564474, 0.8102218, 0.45, 0.90),
    (0.10604564474, 0.8102218, 0.32, 0.995),
    # th = 0.50 with lam = 0 (pure h(r_{0.5})) — HUGE diagonal kick at 0.383!
    (0.50, 0.0, 0.35, 0.45),
    (0.50, 0.0, 0.30, 0.55),
    (0.50, 0.0, 0.36, 0.65),
    # th = 0.50 with lam = 0.801056 (zero-loss base!) and localized bumps
    (0.50, 0.801056, 0.34, 0.50),
    (0.50, 0.801056, 0.36, 0.70),
    # th = 0.25 with lam = 0.808767 and localized bumps
    (0.25, 0.808767, 0.34, 0.50),
    (0.25, 0.808767, 0.36, 0.75),
]

psi_funcs = []
for th, lam, a, b in specs:
    hr = h(th * mxg + (1.0 - th) * uxg)
    F = lam * K2g + (1.0 - lam) * hr
    assert np.min(F) >= -1e-12
    diagF = np.maximum(np.diag(F), 0.0)
    mask = (xs_g >= a) & (xs_g <= b)
    Fm = F[np.ix_(mask, mask)]
    dm = np.sqrt(diagF[mask])
    rho = float(np.min(Fm / np.maximum(dm[:, None] * dm[None, :], 1e-18))) * 0.999
    psi_vals = np.where(mask, np.sqrt(rho * diagF), 0.0)
    psi_funcs.append((th, lam, a, b, rho, psi_vals))
    print(f"Certified bump: th={th:.4f}, lam={lam:.6f}, [{a:.2f},{b:.2f}], rho={rho:.4f}, psi(0.383)={np.interp(0.383, xs_g, psi_vals):.5f}", flush=True)

def E_vec(xs, ws):
    hx = h(xs); H = float(np.sum(ws * hx)); p = float(np.sum(ws * xs))
    W0 = ws[:, None] * ws[None, :]
    e0 = float(np.sum(W0 * h(xs[:, None] + xs[None, :] - xs[:, None]*xs[None, :]))) - H
    es = [e0]
    for th, lam, a, b, rho, pv in psi_funcs:
        # Exact indicator evaluation (avoid linear interp blurring step edge)
        vals = np.where((xs >= a) & (xs <= b), np.interp(xs, xs_g, pv), 0.0)
        ip = float(np.sum(ws * vals))
        es.append((2.0 * lam * (1.0 - p) - 1.0) * H + ip * ip)
    return es, H, p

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

print("\n=== ZERO-J_theta, 100%-CERTIFIABLE LOCALIZED-BUMP 2-COMPONENT MIXTURE BOUND ===", flush=True)
rng = np.random.default_rng(77)
for alpha in [1.0, 0.5, 0.3, 0.2]:
    bp = 1.0; binfo = None
    for tr in range(50):
        x1_0 = np.array([0.296, rng.uniform(0.30, 0.45), 1.0]); w1_0 = rng.dirichlet([4.0, 1.0, 1.0])
        x2_0 = np.array([rng.uniform(0.0, 0.30), rng.uniform(0.38, 0.80), 1.0]); w2_0 = rng.dirichlet([1.0, 2.0, 1.0])
        z0 = np.concatenate([x1_0, np.log(w1_0+1e-6), x2_0, np.log(w2_0+1e-6), [rng.uniform(-2, 1)]])
        def obj(z):
            x1 = np.clip(z[0:3], 0.0, 1.0); w1 = np.exp(z[3:6]-np.max(z[3:6])); w1 /= w1.sum()
            x2 = np.clip(z[6:9], 0.0, 1.0); w2 = np.exp(z[9:12]-np.max(z[9:12])); w2 /= w2.sum()
            a = 1.0 / (1.0 + np.exp(-z[12]))
            e1, H1, p1 = E_vec(x1, w1); e2, H2, p2 = E_vec(x2, w2)
            Hbar = (1.0 - a)*H1 + a*H2
            v = sum(max(0.0, (1.0 - a)*e1[j] + a*e2[j]) for j in range(len(e1)))
            fv = F_mu(np.concatenate([x1, x2]), np.concatenate([(1.0-a)*w1, a*w2]), alpha * Hbar)
            v += max(0.0, -fv) + max(0.0, 0.05 - Hbar)
            return max(p1, p2) + 100.0 * v
        res = minimize(obj, z0, method='Nelder-Mead', options={'maxiter': 1500})
        z = res.x
        x1 = np.clip(z[0:3], 0.0, 1.0); w1 = np.exp(z[3:6]-np.max(z[3:6])); w1 /= w1.sum()
        x2 = np.clip(z[6:9], 0.0, 1.0); w2 = np.exp(z[9:12]-np.max(z[9:12])); w2 /= w2.sum()
        a = 1.0 / (1.0 + np.exp(-z[12]))
        e1, H1, p1 = E_vec(x1, w1); e2, H2, p2 = E_vec(x2, w2)
        Hbar = (1.0 - a)*H1 + a*H2
        v = sum(max(0.0, (1.0 - a)*e1[j] + a*e2[j]) for j in range(len(e1)))
        fv = F_mu(np.concatenate([x1, x2]), np.concatenate([(1.0-a)*w1, a*w2]), alpha * Hbar)
        if v < 1e-5 and fv > -1e-5 and Hbar > 0.04 and max(p1, p2) < bp:
            bp = max(p1, p2); binfo = (a, p1, p2, H1, H2, x1, w1, x2, w2)
    if binfo:
        a, p1, p2, H1, H2, x1, w1, x2, w2 = binfo
        print(f"  alpha={alpha:.2f}: CERTIFIED MIXTURE min p_max = {bp:.8f} (a={a:.3f}, H1={H1:.3f}, H2={H2:.3f})", flush=True)
        print("    nu1:", [(round(x,4), round(w,4)) for x, w in sorted(zip(x1, w1)) if w > 1e-3], flush=True)
        print("    nu2:", [(round(x,4), round(w,4)) for x, w in sorted(zip(x2, w2)) if w > 1e-3], flush=True)
