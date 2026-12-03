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
# PART 1: EXACT PRIMAL MINIMIZATION OVER CONDITIONAL I.I.D. (mu, J)
#   Fix explicit atoms x_0 = 0.0 and x_{K-1} = 1.0, plus K-2 interior atoms!
#   Also test:
#     (a) J = mu x mu (G = 1)
#     (b) J = sum_{g=1}^G alpha_g (nu_g x nu_g) (general cond-iid, G = 3, 4)
#     (c) J = (1-s)*(mu x mu) + s*diag(mu)
# ==============================================================================
print("=== PART 1: EXACT PRIMAL min E[X] over conditional i.i.d. (mu, J) ===", flush=True)

def solve_primal_exact(G=3, n_int=3, thetas=(th_star,), g2_on=True, restarts=25):
    # Support: [0.0, x_1, ..., x_{n_int}, 1.0], total K = n_int + 2
    K = n_int + 2
    rng = np.random.default_rng(1905 + G * 17)
    best_p = 1.0; best_sol = None
    n_par = n_int + G + G * K
    for r in range(restarts):
        z0 = rng.normal(0.0, 1.5, size=n_par)
        if r == 0:
            # Exact seed for 2-pt mu* = (1-q) d_{0.296} + q d_1
            z0[:n_int] = np.array([-0.86, -0.47, 0.4][:n_int])
            z0[n_int:n_int+G] = 0.0
            z0[n_int+G:] = -2.0
            # Put weight on x_1 and 1.0
            for g in range(G):
                z0[n_int+G + g*K + 1] = 2.0
                z0[n_int+G + g*K + K - 1] = 0.2
        elif r == 1:
            # Seed for 0.3919: x = 0.3829 and 1.0
            z0[:n_int] = np.array([-0.477, 0.0, 1.0][:n_int])
            z0[n_int:n_int+G] = 0.0
            z0[n_int+G:] = -4.0
            for g in range(G):
                z0[n_int+G + g*K + 1] = 3.0
                z0[n_int+G + g*K + K - 1] = -1.2
        elif r == 2:
            # Seed for diagonal mix: g=0 on x_1=0.25, g=1 on x_2=0.50, g=2 on 1.0
            z0[:n_int] = np.array([-1.1, -0.477, 0.2][:n_int])
            z0[n_int:n_int+G] = 0.0
            z0[n_int+G:] = -5.0
            for g in range(min(G, K)):
                z0[n_int+G + g*K + min(g+1, K-1)] = 3.0

        def unpack(z):
            x_int = 1.0 / (1.0 + np.exp(-np.clip(z[:n_int], -12, 12)))
            x = np.concatenate([[0.0], x_int, [1.0]])
            la = z[n_int:n_int+G] - np.max(z[n_int:n_int+G])
            alpha = np.exp(la); alpha /= np.sum(alpha)
            lnu = z[n_int+G:].reshape(G, K)
            lnu = lnu - np.max(lnu, axis=1, keepdims=True)
            nu = np.exp(lnu); nu /= np.sum(nu, axis=1, keepdims=True)
            mu = alpha @ nu
            J = (nu.T * alpha) @ nu
            return x, mu, J

        def eval_z(z):
            x, mu, J = unpack(z)
            hx = h(x)
            H = float(np.dot(mu, hx))
            p = float(np.dot(mu, x))
            viol = 0.0
            if H < 0.05: viol += (0.05 - H)
            W0 = np.outer(mu, mu)
            E0 = float(np.sum(W0 * h(x[:, None] + x[None, :] - x[:, None] * x[None, :])))
            if E0 > H: viol += (E0 - H)
            for th in thetas:
                Eth = float(np.sum(J * h(r_th(x[:, None], x[None, :], th))))
                if Eth > H: viol += (Eth - H)
            if g2_on:
                v2 = float(np.dot(mu, (1.0 - x) * hx)) - (1.0 - c42) * H
                if v2 > 0: viol += v2
            return p, viol, H, x, mu, J

        def loss(z):
            p, v, *_ = eval_z(z)
            return p + 500.0 * v + 50000.0 * v * v

        res = minimize(loss, z0, method='Powell', options={'maxiter': 250, 'ftol': 1e-10})
        p, v, H, x, mu, J = eval_z(res.x)
        if v < 1e-7 and p < best_p:
            best_p = p
            df = float(np.trace(J) - np.sum(mu**2)) / max(1e-12, float(1.0 - np.sum(mu**2)))
            best_sol = (H, x, mu, df, v)
    return best_p, best_sol

for label, G, ths, g2 in [
    ("SANITY: G=1 (mu x mu), G1(0,th*) ONLY",       1, (th_star,), False),
    ("SANITY: G=3 (cond-iid), G1(0,th*) ONLY",      3, (th_star,), False),
    ("G=1 (mu x mu), G1(0,th*) + G2(Thm42)",        1, (th_star,), True),
    ("G=3 (cond-iid), G1(0,th*) + G2(Thm42)",       3, (th_star,), True),
    ("G=3 (cond-iid), G1(0,th*,0.5) + G2(Thm42)",   3, (th_star, 0.5), True),
]:
    pb, sol = solve_primal_exact(G=G, n_int=3, thetas=ths, g2_on=g2, restarts=18)
    if sol:
        H, x, mu, df, v = sol
        keep = mu > 1e-4
        print(f"  {label:44s} | min p = {pb:.8f} | H={H:.4f} | diag_frac={df:.3f}", flush=True)
        print(f"     x={np.round(x[keep], 5)}  mu={np.round(mu[keep], 5)}", flush=True)

# ==============================================================================
# PART 2: QUICK CHECK OF RANK-1 PSD KERNEL Q(x,y) = gamma * g(x) g(y) >= 0!
#   Wait: if we add ONLY ONE rank-1 PSD term to G(x, y):
#     G_tot(x, y) = K2(x, y) + lam2*(h(r_th) - Havg) + alpha*D42 + eta*Havg
#   and we want G_tot(x, y) >= -Q(x, y) where Q >= 0 is PSD (Wait: NO!!
#   We want G_tot = P + Q with P >= 0 entrywise and Q >= 0 PSD!
#   Equivalently: G_tot - Q >= 0 entrywise, with Q >= 0 PSD!
#   Check the matrix G_tot on a grid of 60 points: can we decompose G_tot = P + Q
#   with P >= 0 and Q >= 0 PSD for eta giving c = 0.3919?!)
#   Simple alternating projection (Dykstra / Douglas-Rachford) checks if G_tot in DNN* = S_+ + N!
# ==============================================================================
print("\n=== PART 2: DOUBLY-NONNEGATIVE DUAL CHECK (G = P + Q, P >= 0 entrywise, Q >= 0 PSD) ===", flush=True)
grid = np.concatenate([[0.0], np.linspace(0.01, 0.99, 55), [1.0]])
N = len(grid)
X, Y = np.meshgrid(grid, grid, indexing='ij')
hx = h(X); hy = h(Y)
Havg = 0.5 * (hx + hy)
K2 = h(X + Y - X * Y) - (1.0 - Y) * hx - (1.0 - X) * hy
D42 = 0.5 * ((c42 - X) * hx + (c42 - Y) * hy)
Mth = h(r_th(X, Y, th_star)) - Havg

def is_psd_plus_nonneg(G, iters=400):
    # Project onto C1 = {Q : Q >= 0 PSD} and C2 = {Q : Q <= G entrywise}
    # If Q in C1 cap C2 exists, then P = G - Q >= 0 and Q >= 0 PSD!
    Q = np.zeros_like(G)
    for _ in range(iters):
        # Project Q <= G
        Q = np.minimum(Q, G)
        # Project Q >= 0 PSD
        vals, vecs = np.linalg.eigh(0.5 * (Q + Q.T))
        Q = (vecs * np.maximum(vals, 0.0)) @ vecs.T
    # Measure residual:
    vals = np.linalg.eigvalsh(0.5 * (Q + Q.T))
    min_eig = float(np.min(vals))
    min_P = float(np.min(G - Q))
    return min_P, min_eig

for name, c_try, lam2_try, alpha_try in [
    ("c=0.3830 (no G2)",  0.3830, 0.25, 0.0),
    ("c=0.3850 (+G2)",    0.3850, 2.0,  2.0),
    ("c=0.3900 (+G2)",    0.3900, 5.0,  4.0),
    ("c=0.3915 (+G2)",    0.3915, 8.0,  6.0),
]:
    eta_try = 1.0 - 2.0 * c_try
    G = K2 + lam2_try * Mth + alpha_try * D42 + eta_try * Havg
    # Wait: rescale or search (lam2, alpha) for each c_try!
    min_P, min_eig = is_psd_plus_nonneg(G, iters=300)
    print(f"  {name:20s} | lam2={lam2_try:4.1f}, alpha={alpha_try:4.1f} | min(G-Q)={min_P:+.6f}, min_eig(Q)={min_eig:+.6f}", flush=True)
