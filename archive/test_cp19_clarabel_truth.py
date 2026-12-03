import time
import numpy as np
import scipy.sparse as sp
import clarabel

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

xs = np.array([0.0, 0.05, 0.10, 0.16, 0.22, 0.27, 0.29649, 0.3095, 0.325, 0.34, 0.355, 0.37,
               c42, 0.39, 0.405, 0.425, 0.45, 0.49, 0.54, 0.60, 0.67, 0.75, 0.83, 0.90, 0.95, 0.985, 0.996, 1.0])
G = len(xs)
hx = h(xs)
X = xs[:, None]; Y = xs[None, :]
mx = np.maximum(X, Y); ux = X + Y - X*Y
F42 = lam42 * K2(X, Y) + (1.0 - lam42) * h(th42 * mx + (1.0 - th42) * ux)
R25 = h(0.25 * mx + 0.75 * ux)
R50 = h(0.50 * mx + 0.50 * ux)

# Symmetric indexing for G x G matrices (upper triangle)
iu, ju = np.triu_indices(G)
n_sym = len(iu)
sym_idx = np.zeros((G, G), dtype=int)
sym_idx[iu, ju] = np.arange(n_sym)
sym_idx[ju, iu] = np.arange(n_sym)
sym_mult = np.where(iu == ju, 1.0, 2.0)

# Clarabel PSDTriangleConeT(d) uses column-major upper triangle of d x d matrix with sqrt(2) on off-diagonals!
# Specifically for a d x d symmetric matrix M:
#   svec(M) = [M_{0,0}, sqrt(2)*M_{0,1}, M_{1,1}, sqrt(2)*M_{0,2}, sqrt(2)*M_{1,2}, M_{2,2}, ...]
# Let's build the exact mapping for d = G + 1, where M = [[1, mu^T], [mu, J]]!
d = G + 1
svec_len = d * (d + 1) // 2
sqrt2 = np.sqrt(2.0)

def solve_clarabel_step(p_lim, H_target, H_req, S, w2=0.0, R2=R25, verbose=False):
    use_J2 = (w2 > 1e-12)
    n_vars = 2 * G + (2 if use_J2 else 1) * n_sym

    # Objective q^T z (P_quad = 0)
    q = np.zeros(n_vars)
    c_H = (1.0 - w2) * (2.0 * lam42 * (1.0 - p_lim) - 1.0) - w2
    q[:G] = c_H * hx
    q[2*G : 2*G + n_sym] = (1.0 - w2) * F42[iu, ju] * sym_mult
    if use_J2:
        q[2*G + n_sym : 2*G + 2*n_sym] = w2 * R2[iu, ju] * sym_mult

    # Build A z + s = b, s in K
    rows_A = []
    cols_A = []
    vals_A = []
    b_list = []
    cones = []
    r_cur = 0

    def add_row(col_vals, rhs):
        nonlocal r_cur
        for c, v in col_vals:
            rows_A.append(r_cur); cols_A.append(c); vals_A.append(v)
        b_list.append(rhs)
        r_cur += 1

    # 1. ZeroConeT (equalities: A z = b)
    n_eq_start = r_cur
    # sum mu = 1
    add_row([(i, 1.0) for i in range(G)], 1.0)
    # sum h(x) mu = H_target
    if H_target is not None:
        add_row([(i, hx[i]) for i in range(G)], H_target)
    # sum e = H_req
    add_row([(G + i, 1.0) for i in range(G)], H_req)
    # J1 1 - mu = 0
    for i in range(G):
        cv = [(i, -1.0)]
        for j in range(G):
            cv.append((2*G + sym_idx[i, j], 1.0))
        add_row(cv, 0.0)
    if use_J2:
        for i in range(G):
            cv = [(i, -1.0)]
            for j in range(G):
                cv.append((2*G + n_sym + sym_idx[i, j], 1.0))
            add_row(cv, 0.0)
    cones.append(clarabel.ZeroConeT(r_cur - n_eq_start))

    # 2. NonnegativeConeT (A z <= b  <=>  A z + s = b, s >= 0)
    n_nn_start = r_cur
    # x^T mu <= p_lim
    add_row([(i, xs[i]) for i in range(G)], p_lim)
    # (c42 - x)^T e <= S
    add_row([(G + i, c42 - xs[i]) for i in range(G)], S)
    # e_i - h_i mu_i <= 0
    for i in range(G):
        add_row([(G + i, 1.0), (i, -hx[i])], 0.0)
    # All variables >= 0  <=>  -z_k <= 0
    for k in range(n_vars):
        add_row([(k, -1.0)], 0.0)
    cones.append(clarabel.NonnegativeConeT(r_cur - n_nn_start))

    # 3. PSDTriangleConeT(d) for M1 = [[1, mu^T], [mu, J1]] >= 0
    # s = b - A z = svec(M1) >=_PSD 0
    # So for (0, 0): b = 1, A = 0
    # For (0, j+1): b = 0, A has -sqrt(2) on mu_j
    # For (i+1, j+1) with i <= j: b = 0, A has -(1 if i==j else sqrt(2)) on J_{ij}
    def add_psd_cone(offset_J):
        nonlocal r_cur
        for col in range(d):
            for row in range(col + 1):
                if row == 0 and col == 0:
                    add_row([], 1.0)
                elif row == 0:
                    add_row([(col - 1, -sqrt2)], 0.0)
                else:
                    i, j = row - 1, col - 1
                    w = 1.0 if i == j else sqrt2
                    add_row([(offset_J + sym_idx[i, j], -w)], 0.0)
        cones.append(clarabel.PSDTriangleConeT(d))

    add_psd_cone(2*G)
    if use_J2:
        add_psd_cone(2*G + n_sym)

    A = sp.csc_matrix((vals_A, (rows_A, cols_A)), shape=(r_cur, n_vars))
    P_zero = sp.csc_matrix((n_vars, n_vars))
    b = np.array(b_list, dtype=np.float64)

    settings = clarabel.DefaultSettings()
    settings.verbose = verbose
    settings.tol_gap_abs = 1e-10
    settings.tol_gap_rel = 1e-10
    settings.tol_feas = 1e-10
    solver = clarabel.DefaultSolver(P_zero, q, A, b, cones, settings)
    sol = solver.solve()
    if str(sol.status) not in ("Solved", "AlmostSolved"):
        return None, None, str(sol.status)
    mu = sol.x[:G]
    return sol.obj_val, (mu, sol.obj_val_dual), str(sol.status)

t0 = time.time()
p_test = 0.38340
print(f"=== CLARABEL 1e-10 EXACT PRIMAL-DUAL SDP ON 28-POINT GRID AT p = {p_test} ===", flush=True)
for w2 in [0.0, 0.03, 0.08]:
    print(f"\n--- p = {p_test}, w2 = {w2:.2f} (R2 = mix(0.25)) ---", flush=True)
    for Ht, alpha, S in [(0.77, 0.0, 0.0), (0.77, 0.2, 0.0), (0.77, 0.3, 0.0),
                         (0.77, 0.4, 0.0), (0.77, 0.5, 0.0), (0.77, 0.7, 0.0),
                         (0.77, 0.5, 0.015), (0.77, 0.5, 0.025),
                         (0.50, 0.5, 0.015), (0.50, 0.7, 0.015)]:
        val, info, st = solve_clarabel_step(p_test, Ht, alpha*Ht, S, w2=w2, R2=R25)
        mu, dval = info
        atoms = [(round(xs[i],4), round(mu[i],4)) for i in range(G) if mu[i] > 1e-3]
        print(f"  H={Ht:.2f}, a={alpha:.1f}, S={S:.3f}: EXACT = {val:+.6f} (gap={abs(val-dval):.1e}) atoms={atoms[:5]}", flush=True)
print(f"\nTotal time: {time.time() - t0:.2f}s", flush=True)
