import numpy as np
from scipy.optimize import linprog
import clarabel
from scipy import sparse

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

c42 = 0.382885259

def build_dense_grid():
    return np.unique(np.concatenate([
        [0.0, 0.01, 0.03, 0.06, 0.09, 0.111, 0.14, 0.18, 0.22, 0.26],
        np.linspace(0.285, 0.395, 18),
        [0.43, 0.50, 0.60, 0.72, 0.84, 0.92, 0.97, 0.995, 0.9995, 1.0]
    ]))

def svec_map(n):
    idx = {}; k = 0
    for j in range(n):
        for i in range(j + 1):
            idx[(i, j)] = k; k += 1
    return idx, k

def clarabel_multi_t0(lam, th, t0_list, p_lim, g, L_fl_fixed):
    """
    Maximize sum_r c_r * (c42 - t0_r) subject to c_r >= 0 AND
      L(mu, J) + L_fl_fixed * H(mu) >= sum_r c_r * int (x - t0_r)_+ h(x) dmu(x)
    certified by Clarabel RLT-copositive SDP on grid g!
    """
    n = len(g)
    idx, m = svec_map(n)
    hx = h(g)
    K = len(t0_list)
    psis = [np.maximum(0.0, g - t0) * hx for t0 in t0_list]
    X = g[:, None]; Y = g[None, :]
    ux = X + Y - X * Y; mx = np.maximum(X, Y)
    R0 = h(ux)
    Rth = h(th * mx + (1.0 - th) * ux)

    off_P = 0
    off_S = m
    off_phi = 2 * m
    off_w = off_phi + n
    off_c = off_w + n
    nvar = off_c + K

    q = np.zeros(nvar)
    for r, t0 in enumerate(t0_list):
        q[off_c + r] = -(c42 - t0)

    rows = []; cols = []; vals = []; b_list = []
    row_idx = 0; cones = []; s2 = np.sqrt(2.0)

    for j in range(n):
        for i in range(j + 1):
            k = idx[(i, j)]
            scale = 1.0 if i == j else (1.0 / s2)
            rows.append(row_idx); cols.append(off_P + k); vals.append(scale)
            if i == j:
                rows.append(row_idx); cols.append(off_phi + i); vals.append(2.0)
            else:
                rows.append(row_idx); cols.append(off_phi + i); vals.append(1.0)
                rows.append(row_idx); cols.append(off_phi + j); vals.append(1.0)
            b_list.append(Rth[i, j]); row_idx += 1
    cones.append(clarabel.NonnegativeConeT(m))

    for j in range(n):
        for i in range(j + 1):
            k = idx[(i, j)]
            scale = 1.0 if i == j else (1.0 / s2)
            rows.append(row_idx); cols.append(off_P + k); vals.append(-(1.0 - lam) * scale)
            rows.append(row_idx); cols.append(off_S + k); vals.append(scale)
            if i == j:
                rows.append(row_idx); cols.append(off_phi + i); vals.append(-2.0 * (1.0 - lam))
                rows.append(row_idx); cols.append(off_w + i); vals.append(2.0 * (p_lim - g[i]))
            else:
                rows.append(row_idx); cols.append(off_phi + i); vals.append(-(1.0 - lam))
                rows.append(row_idx); cols.append(off_phi + j); vals.append(-(1.0 - lam))
                rows.append(row_idx); cols.append(off_w + j); vals.append(p_lim - g[i])
                rows.append(row_idx); cols.append(off_w + i); vals.append(p_lim - g[j])
            for r in range(K):
                rows.append(row_idx); cols.append(off_c + r); vals.append(0.5 * (psis[r][i] + psis[r][j]))
            b_list.append(lam * R0[i, j] - 0.5 * (1.0 - L_fl_fixed) * (hx[i] + hx[j]))
            row_idx += 1
    cones.append(clarabel.NonnegativeConeT(m))

    for col in range(off_w, nvar):
        rows.append(row_idx); cols.append(col); vals.append(-1.0); b_list.append(0.0); row_idx += 1
    cones.append(clarabel.NonnegativeConeT(n + K))

    for k in range(m):
        rows.append(row_idx); cols.append(off_P + k); vals.append(-1.0); b_list.append(0.0); row_idx += 1
    cones.append(clarabel.PSDTriangleConeT(n))

    for k in range(m):
        rows.append(row_idx); cols.append(off_S + k); vals.append(-1.0); b_list.append(0.0); row_idx += 1
    cones.append(clarabel.PSDTriangleConeT(n))

    P_quad = sparse.csc_matrix((nvar, nvar))
    A = sparse.csc_matrix((vals, (rows, cols)), shape=(row_idx, nvar))
    b = np.array(b_list, dtype=np.float64)
    settings = clarabel.DefaultSettings(); settings.verbose = False
    settings.tol_gap_abs = 1e-9; settings.tol_gap_rel = 1e-9; settings.tol_feas = 1e-9
    sol = clarabel.DefaultSolver(P_quad, q, A, b, cones, settings).solve()
    cs_vec = np.array(sol.x[off_c:off_c+K])
    tot = float(np.sum(cs_vec * (c42 - np.array(t0_list))))
    return tot, cs_vec, str(sol.status)

g = build_dense_grid()
p_test = 0.38320
t0s = [0.305, 0.315, 0.325, 0.332, 0.340, 0.350, 0.360]
print(f"=== MULTI-t0 PIECEWISE-LINEAR STABILITY TEST AT p = {p_test:.5f} ===", flush=True)
for lam, th, Lfl in [
    (0.836, 0.160, 0.000682),
    (0.840, 0.170, 0.000737),
    (0.844, 0.185, 0.000838),
    (0.832, 0.150, 0.000642),
    (0.828, 0.140, 0.000605),
]:
    tot, cs_vec, st = clarabel_multi_t0(lam, th, t0s, p_test, g, Lfl)
    nz = [(t0s[r], round(cs_vec[r], 5)) for r in range(len(t0s)) if cs_vec[r] > 1e-4]
    print(f"  ({lam:.3f},{th:.3f}) Lfl={Lfl:.6f}: total_kick={tot:.6f}, score={tot/Lfl:.4f} ({st[:3]}) | active={nz}", flush=True)
