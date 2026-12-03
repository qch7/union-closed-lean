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

def build_cert_grid():
    # Clean 45-point grid with extra density around [0.27, 0.40] and [0.05, 0.16] and near 0, 1!
    return np.unique(np.concatenate([
        [0.0, 0.002, 0.01, 0.03, 0.06, 0.09, 0.115, 0.145, 0.18, 0.22, 0.26],
        np.linspace(0.28, 0.40, 21),
        [0.43, 0.48, 0.55, 0.64, 0.74, 0.84, 0.91, 0.96, 0.99, 0.998, 1.0]
    ]))

def eval_h_hat_basis(x, g):
    """
    Evaluate the n continuous h-hat basis functions e_0(x), ..., e_{n-1}(x) at array x in [0, 1].
    On [g[0]=0, g[1]]: e_1(x) = h(x)/h(g[1]), e_0(x) = 1 - e_1(x).
    On [g[-2], g[-1]=1]: e_{n-2}(x) = h(x)/h(g[-2]), e_{n-1}(x) = 1 - e_{n-2}(x).
    On all interior intervals [g[i], g[i+1]]: standard linear hat interpolation!
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(g)
    E = np.zeros((len(x), n), dtype=np.float64)
    idx = np.searchsorted(g, x, side='right') - 1
    idx = np.clip(idx, 0, n - 2)
    h1 = float(h(g[1]))
    hm2 = float(h(g[-2]))
    hx = h(x)
    for k in range(len(x)):
        i = idx[k]
        if i == 0:
            t = hx[k] / h1
        elif i == n - 2:
            t = 1.0 - hx[k] / hm2
        else:
            t = (x[k] - g[i]) / (g[i + 1] - g[i])
        E[k, i] = 1.0 - t
        E[k, i + 1] = t
    return E

def svec_map(n):
    idx = {}; k = 0
    for j in range(n):
        for i in range(j + 1):
            idx[(i, j)] = k; k += 1
    return idx, k

def unpack_sym(vec, n, idx):
    M = np.zeros((n, n), dtype=np.float64)
    s2 = np.sqrt(2.0)
    for j in range(n):
        for i in range(j + 1):
            val = vec[idx[(i, j)]] * (1.0 if i == j else (1.0 / s2))
            M[i, j] = val; M[j, i] = val
    return M

def clarabel_solve_full(lam, th, t0, p_lim, g, mode="Lfl", L_fl_fixed=None, delta_cap=None, Hc=None, eps_pad=0.0):
    """Solve Clarabel and return (z, status, P, S, phi, w, v). Adds eps_pad margin on G1, G2 at grid nodes if desired."""
    n = len(g)
    idx, m = svec_map(n)
    hx = h(g)
    psi = np.maximum(0.0, g - t0) * hx
    X = g[:, None]; Y = g[None, :]
    ux = X + Y - X * Y; mx = np.maximum(X, Y)
    R0 = h(ux)
    Rth = h(th * mx + (1.0 - th) * ux)

    use_v = (delta_cap is not None) or (mode == "chi")
    off_P = 0
    off_S = m
    off_phi = 2 * m
    off_w = off_phi + n
    off_v = off_w + n
    off_z = off_v + (n if use_v else 0)
    nvar = off_z + 1

    q = np.zeros(nvar)
    q[off_z] = 1.0 if mode == "Lfl" else -1.0

    rows = []; cols = []; vals = []; b_list = []
    row_idx = 0; cones = []; s2 = np.sqrt(2.0)

    # G1 >= eps_pad * (h_i + h_j)? No, at (0,0) and (1,1) Rth=0 so pad proportional to (h_i + h_j) or 0!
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
            b_list.append(Rth[i, j] - eps_pad * 0.5 * (hx[i] + hx[j])); row_idx += 1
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
                if delta_cap is not None:
                    rows.append(row_idx); cols.append(off_v + i); vals.append(2.0 * (delta_cap - hx[i]))
                elif mode == "chi":
                    rows.append(row_idx); cols.append(off_v + i); vals.append(2.0 * (hx[i] - Hc))
            else:
                rows.append(row_idx); cols.append(off_phi + i); vals.append(-(1.0 - lam))
                rows.append(row_idx); cols.append(off_phi + j); vals.append(-(1.0 - lam))
                rows.append(row_idx); cols.append(off_w + j); vals.append(p_lim - g[i])
                rows.append(row_idx); cols.append(off_w + i); vals.append(p_lim - g[j])
                if delta_cap is not None:
                    rows.append(row_idx); cols.append(off_v + j); vals.append(delta_cap - hx[i])
                    rows.append(row_idx); cols.append(off_v + i); vals.append(delta_cap - hx[j])
                elif mode == "chi":
                    rows.append(row_idx); cols.append(off_v + j); vals.append(hx[i] - Hc)
                    rows.append(row_idx); cols.append(off_v + i); vals.append(hx[j] - Hc)

            base_const = lam * R0[i, j] - 0.5 * (hx[i] + hx[j]) - eps_pad * 0.5 * (hx[i] + hx[j])
            if mode == "Lfl":
                rows.append(row_idx); cols.append(off_z); vals.append(-0.5 * (hx[i] + hx[j]))
                b_list.append(base_const)
            elif mode == "cs":
                rows.append(row_idx); cols.append(off_z); vals.append(0.5 * (psi[i] + psi[j]))
                b_list.append(base_const + 0.5 * L_fl_fixed * (hx[i] + hx[j]))
            elif mode == "gt":
                rows.append(row_idx); cols.append(off_z); vals.append(0.5 * (hx[i] + hx[j]))
                b_list.append(base_const)
            elif mode == "chi":
                rows.append(row_idx); cols.append(off_z); vals.append(0.5 * (hx[i] + hx[j]) - Hc)
                b_list.append(base_const + 0.5 * L_fl_fixed * (hx[i] + hx[j]))
            row_idx += 1
    cones.append(clarabel.NonnegativeConeT(m))

    n_nn = n + (n if use_v else 0)
    for col in range(off_w, off_z):
        rows.append(row_idx); cols.append(col); vals.append(-1.0); b_list.append(0.0); row_idx += 1
    cones.append(clarabel.NonnegativeConeT(n_nn))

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
    settings.tol_gap_abs = 1e-10; settings.tol_gap_rel = 1e-10; settings.tol_feas = 1e-10
    sol = clarabel.DefaultSolver(P_quad, q, A, b, cones, settings).solve()
    P_mat = unpack_sym(sol.x[off_P:off_P+m], n, idx)
    S_mat = unpack_sym(sol.x[off_S:off_S+m], n, idx)
    phi_v = np.array(sol.x[off_phi:off_phi+n])
    w_v = np.array(sol.x[off_w:off_w+n])
    v_v = np.array(sol.x[off_v:off_v+n]) if use_v else np.zeros(n)
    return float(sol.x[off_z]), str(sol.status), P_mat, S_mat, phi_v, w_v, v_v

def eval_continuum_violation(lam, th, t0, p_lim, g, P, S, phi, w, v, mode, z, L_fl_fixed=None, delta_cap=None, Hc=None):
    """Evaluate min G1(x, y) and min G2(x, y) on a dense 400x400 mesh including 1e-9 and 1-1e-9!"""
    # Make PSD strictly nonnegative eigenvalues (project tiny -1e-11 numerical noise to 0)
    evP, VP = np.linalg.eigh(P); P_psd = (VP * np.maximum(evP, 0.0)) @ VP.T
    evS, VS = np.linalg.eigh(S); S_psd = (VS * np.maximum(evS, 0.0)) @ VS.T
    w_pos = np.maximum(w, 0.0); v_pos = np.maximum(v, 0.0)

    pts = np.unique(np.concatenate([
        [0.0, 1e-9, 1e-6, 1e-4, 5e-4],
        np.linspace(0.0, 1.0, 350),
        1.0 - np.array([5e-4, 1e-4, 1e-6, 1e-9]),
        g,
        0.5 * (g[:-1] + g[1:])
    ]))
    E = eval_h_hat_basis(pts, g)
    P_xy = E @ P_psd @ E.T
    S_xy = E @ S_psd @ E.T
    phi_x = E @ phi
    w_x = E @ w_pos
    v_x = E @ v_pos

    hx = h(pts)
    psi_x = np.maximum(0.0, pts - t0) * hx
    X = pts[:, None]; Y = pts[None, :]
    ux = X + Y - X * Y; mx = np.maximum(X, Y)
    R0 = h(ux); Rth = h(th * mx + (1.0 - th) * ux)

    G1 = Rth - P_xy - phi_x[:, None] - phi_x[None, :]
    G2 = (lam * R0 + (1.0 - lam) * (P_xy + phi_x[:, None] + phi_x[None, :])
          - 0.5 * (hx[:, None] + hx[None, :]) - S_xy
          - ((p_lim - X) * w_x[None, :] + (p_lim - Y) * w_x[:, None]))
    if mode == "Lfl":
        G2 += 0.5 * z * (hx[:, None] + hx[None, :])
    elif mode == "cs":
        G2 += 0.5 * L_fl_fixed * (hx[:, None] + hx[None, :]) - 0.5 * z * (psi_x[:, None] + psi_x[None, :])
    elif mode == "gt":
        G2 -= 0.5 * z * (hx[:, None] + hx[None, :])
        G2 -= ((delta_cap - hx[:, None]) * v_x[None, :] + (delta_cap - hx[None, :]) * v_x[:, None])
    elif mode == "chi":
        G2 += 0.5 * L_fl_fixed * (hx[:, None] + hx[None, :]) - z * (0.5 * (hx[:, None] + hx[None, :]) - Hc)
        G2 -= ((hx[:, None] - Hc) * v_x[None, :] + (hx[None, :] - Hc) * v_x[:, None])

    i1 = np.unravel_index(np.argmin(G1), G1.shape)
    i2 = np.unravel_index(np.argmin(G2), G2.shape)
    return (float(G1[i1]), (float(pts[i1[0]]), float(pts[i1[1]]))), (float(G2[i2]), (float(pts[i2[0]]), float(pts[i2[1]])))

g = build_cert_grid()
p_test = 0.38319
lam, th, t0 = 0.836, 0.160, 0.332
print(f"=== CONTINUUM [0,1]^2 AUDIT OF h-HAT BASIS CERTIFICATES AT p = {p_test:.5f} (n={len(g)}) ===", flush=True)

Lfl, st, P, S, phi, w, v = clarabel_solve_full(lam, th, t0, p_test, g, mode="Lfl")
g1, g2 = eval_continuum_violation(lam, th, t0, p_test, g, P, S, phi, w, v, "Lfl", Lfl)
print(f"  Lfl={Lfl:.6f} ({st[:3]}): min G1={g1[0]:+.3e}@{tuple(round(a,4) for a in g1[1])} | min G2={g2[0]:+.3e}@{tuple(round(a,4) for a in g2[1])}", flush=True)

cs, st, P, S, phi, w, v = clarabel_solve_full(lam, th, t0, p_test, g, mode="cs", L_fl_fixed=Lfl + 5e-6)
g1, g2 = eval_continuum_violation(lam, th, t0, p_test, g, P, S, phi, w, v, "cs", cs, L_fl_fixed=Lfl + 5e-6)
print(f"  cs={cs:.5f} ({st[:3]}): min G1={g1[0]:+.3e}@{tuple(round(a,4) for a in g1[1])} | min G2={g2[0]:+.3e}@{tuple(round(a,4) for a in g2[1])}", flush=True)

gt, st, P, S, phi, w, v = clarabel_solve_full(lam, th, t0, p_test, g, mode="gt", delta_cap=0.29)
g1, g2 = eval_continuum_violation(lam, th, t0, p_test, g, P, S, phi, w, v, "gt", gt, delta_cap=0.29)
print(f"  gt(.29)={gt:.5f} ({st[:3]}): min G1={g1[0]:+.3e}@{tuple(round(a,4) for a in g1[1])} | min G2={g2[0]:+.3e}@{tuple(round(a,4) for a in g2[1])}", flush=True)

chi, st, P, S, phi, w, v = clarabel_solve_full(lam, th, t0, p_test, g, mode="chi", L_fl_fixed=Lfl + 5e-6, Hc=0.88)
g1, g2 = eval_continuum_violation(lam, th, t0, p_test, g, P, S, phi, w, v, "chi", chi, L_fl_fixed=Lfl + 5e-6, Hc=0.88)
print(f"  chi(.88)={chi:.5f} ({st[:3]}): min G1={g1[0]:+.3e}@{tuple(round(a,4) for a in g1[1])} | min G2={g2[0]:+.3e}@{tuple(round(a,4) for a in g2[1])}", flush=True)
