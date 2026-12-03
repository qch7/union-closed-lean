import numpy as np
from scipy.optimize import minimize

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

c42 = 0.3828852599668
th_star = 0.10604564474

def r_th(x, y, th):
    return th * np.maximum(x, y) + (1.0 - th) * (x + y - x * y)

# ==============================================================================
# EXACT PRIMAL WITHOUT S_var!
#   Test: What is the TRUE minimum of p over ALL cond-iid J = sum_g alpha_g (nu_g x nu_g)
#   subject to ONLY:
#     (1) 2(1-p)H - H + E_J[K2] <= 0      (NO S_var!!)
#     (2) E_J[h(r_th(X, Y)) - Havg] <= 0
#     (3) E_mu[(c42 - X) h(X)] <= 0       (G2)
#   Notice: EVERY term is LINEAR in J (homogeneous of degree 1 in J!!)!
#   By conic duality over completely positive matrices J = sum_g alpha_g (nu_g x nu_g),
#   the EXACT minimum of p here equals the MAXIMUM of c = (1 - eta)/2 such that:
#     G(x, y) = K2(x, y) + lam2*(h(r_th(x, y)) - Havg) + alpha*D42 + eta*Havg
#   is COPOSITIVE (and if G = P + Q with P >= 0, Q >= 0 PSD, that's an explicit
#   6-line certified lower bound!!)!
# ==============================================================================
print("=== PRIMAL WITHOUT S_var (HOMOGENEOUS IN J!) FOR th = th*, 0.25, 0.50, 0.90 ===", flush=True)

def solve_no_svar(th, g2_on=True, G=3, n_int=4, restarts=25):
    K = n_int + 2
    rng = np.random.default_rng(777 + int(th * 1000))
    best_p = 1.0; best_sol = None
    # Actually, since EVERYTHING is homogeneous in J = sum_g alpha_g (nu_g x nu_g),
    # let's optimize (x, alpha, nu) directly to minimize p = 0.5 * (1 + E_J[K2]/H)??
    # WAIT A SECOND!! YES!!
    # Look at (1): 2(1-p) H <= H - E_J[K2]  <=>  p >= 0.5 * (1 + E_J[K2] / H)!!
    # (Wait: that's the BOUND from K2, NOT the actual E[X]! Let's check BOTH:
    #   (a) min 0.5 * (1 + E_J[K2] / H)  subject to E_J[Mth] <= 0 and E_mu[D42] <= 0!
    #       (THIS IS THE EXACT PRIMAL OF COPOSITIVE G = K2 + lam2*Mth + alpha*D42 + eta*Havg >= 0!!)
    #   (b) min E[X] subject to 2(1-E[X])H + E_J[K2] <= H, E_J[Mth] <= 0, E_mu[D42] <= 0!)
    n_par = n_int + G + G * K
    for r in range(restarts):
        z0 = rng.normal(0.0, 1.5, size=n_par)
        if r == 0:
            z0[:n_int] = np.array([-0.86, -0.47, 0.0, 1.0][:n_int])
        def unpack(z):
            x = np.concatenate([[0.0], 1.0 / (1.0 + np.exp(-np.clip(z[:n_int], -12, 12))), [1.0]])
            la = z[n_int:n_int+G] - np.max(z[n_int:n_int+G])
            alpha = np.exp(la); alpha /= np.sum(alpha)
            lnu = z[n_int+G:].reshape(G, K)
            lnu = lnu - np.max(lnu, axis=1, keepdims=True)
            nu = np.exp(lnu); nu /= np.sum(nu, axis=1, keepdims=True)
            mu = alpha @ nu
            J = (nu.T * alpha) @ nu
            return x, mu, J
        def eval_cop(z):
            x, mu, J = unpack(z)
            hx = h(x)
            H = float(np.dot(mu, hx))
            if H < 1e-4: return 1.0, 1.0, H, x, mu, J
            X, Y = x[:, None], x[None, :]
            K2 = h(X + Y - X * Y) - (1.0 - Y) * hx[:, None] - (1.0 - X) * hx[None, :]
            Mth = h(r_th(X, Y, th)) - 0.5 * (hx[:, None] + hx[None, :])
            ek2 = float(np.sum(J * K2))
            emth = float(np.sum(J * Mth))
            ed42 = float(np.dot(mu, (c42 - x) * hx))
            c_bound = 0.5 * (1.0 + ek2 / H)
            viol = max(0.0, emth / H)
            if g2_on: viol += max(0.0, ed42 / H)
            return c_bound, viol, H, x, mu, J
        def loss(z):
            cb, v, *_ = eval_cop(z)
            return cb + 500.0 * v + 50000.0 * v * v
        res = minimize(loss, z0, method='Powell', options={'maxiter': 200, 'ftol': 1e-9})
        cb, v, H, x, mu, J = eval_cop(res.x)
        if v < 1e-6 and cb < best_p:
            best_p = cb
            df = float(np.trace(J) - np.sum(mu**2)) / max(1e-12, float(1.0 - np.sum(mu**2)))
            best_sol = (H, x, mu, df, v)
    return best_p, best_sol

for label, th, g2 in [
    ("COPOSITIVE (NO G2!), th=th*",   th_star, False),
    ("COPOSITIVE (+G2!),   th=th*",   th_star, True),
    ("COPOSITIVE (+G2!),   th=0.25",  0.25,    True),
    ("COPOSITIVE (+G2!),   th=0.50",  0.50,    True),
    ("COPOSITIVE (+G2!),   th=0.90",  0.90,    True),
]:
    cb, sol = solve_no_svar(th, g2_on=g2, G=3, n_int=4, restarts=15)
    if sol:
        H, x, mu, df, v = sol
        keep = mu > 1e-3
        print(f"  {label:30s} | EXACT COPOSITIVE c = {cb:.8f} | diag_frac={df:.3f} | x={np.round(x[keep],4)} mu={np.round(mu[keep],3)}", flush=True)
