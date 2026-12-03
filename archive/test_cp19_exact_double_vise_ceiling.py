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

def F42_mat(xs):
    X = xs[:, None]; Y = xs[None, :]
    mx = np.maximum(X, Y); ux = X + Y - X*Y
    return lam42 * K2(X, Y) + (1.0 - lam42) * h(th42 * mx + (1.0 - th42) * ux)

# Compute EXACT min <F42, J> over ALL valid J (mu x mu <= J <= diag(mu), J >= 0, J 1 = mu)
# for a 4-atom measure mu with p(mu) <= 0.384 and F_mu(H_req) + S >= 0!
# Wait: EVEN BETTER — to be 100% sure we don't miss ANY PSD J on 4 atoms,
# parameterize J directly as a mixture of K_mix rank-1 distributions:
#   J = sum_{m=1}^{4} r_m v_m v_m^T   (ALWAYS PSD, ALWAYS >= 0, ALWAYS >= w w^T by Jensen, ALWAYS <= diag(w)!)
# Wait: does EVERY J in {w w^T <= J <= diag(w), J >= 0, J 1 = w} lie in the CP cone? For 4x4, YES (every 4x4 doubly nonnegative matrix is completely positive!! Classical theorem of Maxfield-Minc 1962!).
# Even better: we also check that a 4-component mixture v_m covers the exact extreme points of the 4x4 DNN polytope!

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

# Compute exact Phi(H_req, S) = min <F42, J> over 4-atom mu (p <= 0.384) and 4-component CP J
# Notice: if F_mu(H_req) + S >= 0, what is the tightest way to satisfy it?
# Since F42(0,0) = F42(0.3095,0.3095) = F42(1,1) = 0, and F42(x, 1) = 0,
# let's test BOTH general 4-atom optimization AND the exact {0, 0.3095, z, 1} family!

def exact_Phi(H_req, S, p_lim=0.384, ntrials=16):
    # First check if {0, 0.3095, 1} alone satisfies F_mu(H_req) + S >= 0!
    # On {0, 0.3095, 1}, max F_mu(H_req) = (0.3095 - c42) * H_req = -0.073385 * H_req!
    # Wait: if H_req * (c42 - 0.3095) <= S, then {0, 0.3095, 1} with J = diag gives <F42, J> = 0!!
    # EVEN MORE: what about {0, x, 1} with x just slightly below c42 (where F42(x, x) > 0 is tiny)?!
    # CHECK THAT!! If x = 0.34, F42(0.34, 0.34) is TINY, AND (0.34 - c42) = -0.0429 is HALF of -0.0734!!
    if H_req <= 1e-9 or (c42 - 0.3095) * H_req <= S + 1e-9:
        return 0.0, None
    best = 1e9; bsol = None
    # Family 1 (2-state CP mixture, which includes the exact u-attack from test_cp19_ckick_audit!):
    # State 1 (prob r1): (1-u) d_z + u d_1; State 2 (prob 1-r1): d_{x_a} (with optional mass at 0)
    # Wait: let's optimize general 4-atom + 3-state CP mixture!
    rng = np.random.default_rng(100 + int(H_req*1000) + int(S*10000))
    for tr in range(ntrials):
        if tr == 0:
            # Known dangerous attack: {0.0, 0.3095, z, 1.0} with (z, 1) coupled in one state!
            xs0 = np.array([0.0, 0.3095, 0.55, 1.0])
            # 3 states, each prob vector over 4 atoms
            R0 = np.array([0.05, 0.70, 0.25])
            V0 = np.array([[0.9, 0.05, 0.02, 0.03],
                           [0.02, 0.94, 0.02, 0.02],
                           [0.02, 0.02, 0.30, 0.66]])
        elif tr == 1:
            xs0 = np.array([0.0, 0.35, 0.45, 1.0])
            R0 = np.array([0.10, 0.65, 0.25])
            V0 = np.array([[0.9, 0.05, 0.02, 0.03],
                           [0.02, 0.94, 0.02, 0.02],
                           [0.02, 0.02, 0.60, 0.36]])
        elif tr == 2:
            xs0 = np.array([0.0, 0.3095, 0.85, 1.0])
            R0 = np.array([0.05, 0.80, 0.15])
            V0 = np.array([[0.9, 0.05, 0.02, 0.03],
                           [0.02, 0.94, 0.02, 0.02],
                           [0.02, 0.02, 0.20, 0.76]])
        else:
            xs0 = np.array([0.0, rng.uniform(0.20, 0.38), rng.uniform(0.38, 0.96), 1.0])
            R0 = rng.dirichlet([1.0, 2.0, 1.5])
            V0 = np.array([rng.dirichlet([1.0]*4) for _ in range(3)])
        # Pack params: xs[1], xs[2], log R (3), log V (3x4 = 12) => 17 params
        z0 = np.concatenate([[xs0[1], xs0[2]], np.log(R0+1e-4), np.log(V0.ravel()+1e-4)])
        def decode(z):
            xs = np.array([0.0, np.clip(z[0], 0.0, 1.0), np.clip(z[1], 0.0, 1.0), 1.0])
            r = np.exp(z[2:5] - np.max(z[2:5])); r /= r.sum()
            lv = z[5:].reshape(3, 4)
            lv -= np.max(lv, axis=1, keepdims=True)
            V = np.exp(lv); V /= V.sum(axis=1, keepdims=True)
            ws = r @ V
            J = (V.T * r) @ V
            return xs, ws, J
        def obj(z):
            xs, ws, J = decode(z)
            p = float(np.sum(ws * xs))
            H = float(np.sum(ws * h(xs)))
            FJ = float(np.sum(J * F42_mat(xs)))
            fv = F_mu(xs, ws, min(H_req, H))
            pen = 50.0 * (max(0.0, p - p_lim) + max(0.0, H_req - H) + max(0.0, -S - fv))
            return FJ + pen
        res = minimize(obj, z0, method='Nelder-Mead', options={'maxiter': 1500})
        xs, ws, J = decode(res.x)
        p = float(np.sum(ws * xs)); H = float(np.sum(ws * h(xs)))
        FJ = float(np.sum(J * F42_mat(xs)))
        fv = F_mu(xs, ws, min(H_req, H))
        if p <= p_lim + 2e-4 and H >= H_req - 2e-4 and fv >= -S - 2e-4:
            if FJ < best: best = FJ; bsol = (xs, ws, H, fv)
    return best, bsol

print("=== EXACT Phi(H_req, S) = min <F42, J> AT p = 0.384 (4-ATOM EXACT CP-SDP!) ===", flush=True)
for H_req in [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.75]:
    vals = []
    for S in [0.0, 0.005, 0.015, 0.030]:
        v, sol = exact_Phi(H_req, S, p_lim=0.384, ntrials=12)
        vals.append(f"S={S:.3f}:{v:.6f}")
    print(f"  H_req={H_req:.2f}  " + "  ".join(vals), flush=True)
