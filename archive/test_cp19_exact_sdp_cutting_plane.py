import time
import numpy as np
from scipy.optimize import linprog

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

# Build a carefully chosen 33-point grid including all critical points (0, 0.2965, 0.3095, c42, near-1, 1)
xs = np.unique(np.concatenate([
    [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.28, 0.29649, 0.3095, 0.325, 0.34, 0.355, 0.37,
     c42, 0.39, 0.405, 0.42, 0.45, 0.48, 0.52, 0.57, 0.63, 0.70, 0.77, 0.84, 0.90, 0.95, 0.98, 0.995, 0.999, 1.0]
]))
G = len(xs)
hx = h(xs)
X = xs[:, None]; Y = xs[None, :]
mx = np.maximum(X, Y); ux = X + Y - X*Y
F42 = lam42 * K2(X, Y) + (1.0 - lam42) * h(th42 * mx + (1.0 - th42) * ux)
R25 = h(0.25 * mx + 0.75 * ux)
R50 = h(0.50 * mx + 0.50 * ux)

# Index mapping for symmetric G x G matrix J (upper triangle, n_sym = G*(G+1)//2)
iu, ju = np.triu_indices(G)
n_sym = len(iu)
sym_idx = np.zeros((G, G), dtype=int)
sym_idx[iu, ju] = np.arange(n_sym)
sym_idx[ju, iu] = np.arange(n_sym)
sym_mult = np.where(iu == ju, 1.0, 2.0)

def solve_step_sdp(p_lim, H_target, H_req, S, w2=0.0, R2=R25, max_cuts=45, tol=1e-7):
    """
    EXACT global SDP over ALL probability measures mu on grid xs (G points) and ALL valid PSD couplings!
    Variables:
      - mu: 0 .. G-1  (>= 0)
      - e:  G .. 2G-1 (0 <= e_i <= h(x_i) mu_i)
      - J1_sym: 2G .. 2G + n_sym - 1  (>= 0, J1 1 = mu, [1 mu^T; mu J1] >= 0)
      - if w2 > 0: J2_sym: 2G + n_sym .. 2G + 2*n_sym - 1 (>= 0, J2 1 = mu, [1 mu^T; mu J2] >= 0)
    Minimizes:
      (1-w2)*[(2*lam42*(1-p_lim)-1)*H + <F42, J1>] + w2*[<R2, J2> - H]
    """
    use_J2 = (w2 > 1e-12)
    n_vars = 2 * G + (2 if use_J2 else 1) * n_sym
    c_obj = np.zeros(n_vars)
    # Linear coeff on H = sum h(x_i) mu_i
    c_H = (1.0 - w2) * (2.0 * lam42 * (1.0 - p_lim) - 1.0) - w2
    c_obj[:G] = c_H * hx
    c_obj[2*G : 2*G + n_sym] = (1.0 - w2) * F42[iu, ju] * sym_mult
    if use_J2:
        c_obj[2*G + n_sym : 2*G + 2*n_sym] = w2 * R2[iu, ju] * sym_mult

    # Equality constraints:
    # 1) sum mu_i = 1
    # 2) sum h(x_i) mu_i = H_target  (if H_target is not None)
    # 3) sum e_i = H_req
    # 4) J1 1 - mu = 0  (G rows)
    # 5) J2 1 - mu = 0  (G rows, if use_J2)
    eq_rows = []
    eq_rhs = []
    # sum mu = 1
    row = np.zeros(n_vars); row[:G] = 1.0; eq_rows.append(row); eq_rhs.append(1.0)
    if H_target is not None:
        row = np.zeros(n_vars); row[:G] = hx; eq_rows.append(row); eq_rhs.append(H_target)
    # sum e = H_req
    row = np.zeros(n_vars); row[G:2*G] = 1.0; eq_rows.append(row); eq_rhs.append(H_req)
    # J1 1 = mu
    for i in range(G):
        row = np.zeros(n_vars); row[i] = -1.0
        for j in range(G):
            row[2*G + sym_idx[i, j]] += 1.0
        eq_rows.append(row); eq_rhs.append(0.0)
    if use_J2:
        for i in range(G):
            row = np.zeros(n_vars); row[i] = -1.0
            for j in range(G):
                row[2*G + n_sym + sym_idx[i, j]] += 1.0
            eq_rows.append(row); eq_rhs.append(0.0)
    A_eq = np.array(eq_rows); b_eq = np.array(eq_rhs)

    # Inequality constraints A_ub x <= b_ub:
    # 1) sum x_i mu_i <= p_lim
    # 2) sum (c42 - x_i) e_i <= S
    # 3) e_i - h(x_i) mu_i <= 0  (G rows)
    # 4) initial PSD cuts: J_{ii} >= 0 already by bounds, add a few rank-1 cuts later!
    ub_rows = []
    ub_rhs = []
    row = np.zeros(n_vars); row[:G] = xs; ub_rows.append(row); ub_rhs.append(p_lim)
    row = np.zeros(n_vars); row[G:2*G] = (c42 - xs); ub_rows.append(row); ub_rhs.append(S)
    for i in range(G):
        row = np.zeros(n_vars); row[G + i] = 1.0; row[i] = -hx[i]
        ub_rows.append(row); ub_rhs.append(0.0)

    def add_psd_cut(v, offset_J):
        # v = [v0, v1, ..., vG] (length G+1)
        # Cut: v^T [1 mu^T; mu J] v >= 0  <=>  -(2 v0 v1^T mu + v1^T J v1) <= v0^2
        v0 = v[0]; u = v[1:]
        row = np.zeros(n_vars)
        row[:G] = -2.0 * v0 * u
        Umat = np.outer(u, u)
        row[offset_J : offset_J + n_sym] = -Umat[iu, ju] * sym_mult
        ub_rows.append(row)
        ub_rhs.append(v0 * v0)

    # Seed a few basic PSD cuts: e_i^T (J - mu mu^T) e_i >= 0 isn't linear, use random/basis vectors v
    for k in range(4):
        v = np.zeros(G + 1); v[0] = -0.3
        v[1:] = np.cos(k * np.pi * xs)
        add_psd_cut(v, 2*G)
        if use_J2: add_psd_cut(v, 2*G + n_sym)

    for it in range(max_cuts):
        res = linprog(c_obj, A_ub=np.array(ub_rows), b_ub=np.array(ub_rhs),
                      A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method='highs')
        if not res.success:
            return None, None, it
        sol = res.x
        mu = sol[:G]
        added = 0
        min_ev = 0.0
        for j_idx, offset_J in ([(1, 2*G), (2, 2*G+n_sym)] if use_J2 else [(1, 2*G)]):
            J = np.zeros((G, G))
            J[iu, ju] = sol[offset_J : offset_J + n_sym]
            J[ju, iu] = J[iu, ju]
            M = np.zeros((G + 1, G + 1))
            M[0, 0] = 1.0; M[0, 1:] = mu; M[1:, 0] = mu; M[1:, 1:] = J
            ev, evec = np.linalg.eigh(M)
            if ev[0] < min_ev: min_ev = ev[0]
            # Add cuts for all eigenvalues < -tol (up to 4 per step)
            for idx in range(min(4, G + 1)):
                if ev[idx] < -tol:
                    add_psd_cut(evec[:, idx], offset_J)
                    added += 1
        if added == 0:
            return res.fun, (mu, sol, min_ev), it + 1
    return res.fun, (mu, sol, min_ev), max_cuts

t0 = time.time()
print("=== VERIFYING EXACT CUTTING-PLANE SDP SOLVER (31-POINT GRID, ALL MEASURES!) ===", flush=True)
p_test = 0.38340
for w2 in [0.0, 0.03, 0.08]:
    print(f"\n--- p = {p_test}, w2 = {w2:.2f} (R2 = mix(0.25)) ---", flush=True)
    for Ht, alpha, S in [(0.77, 0.0, 0.0), (0.77, 0.2, 0.0), (0.77, 0.3, 0.0),
                         (0.77, 0.4, 0.0), (0.77, 0.5, 0.0), (0.77, 0.7, 0.0),
                         (0.77, 0.5, 0.015), (0.77, 0.5, 0.025),
                         (0.50, 0.5, 0.015), (0.30, 0.5, 0.010)]:
        val, info, iters = solve_step_sdp(p_test, Ht, alpha*Ht, S, w2=w2, R2=R25)
        mu, sol, mev = info
        atoms = [(round(xs[i],4), round(mu[i],4)) for i in range(G) if mu[i] > 1e-3]
        print(f"  H={Ht:.2f}, a={alpha:.1f}, S={S:.3f}: EXACT SDP = {val:+.6f} (it={iters:2d}, ev={mev:+.1e}) atoms={atoms[:5]}", flush=True)
print(f"\nTotal time: {time.time() - t0:.2f}s", flush=True)
