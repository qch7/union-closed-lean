import numpy as np
import clarabel
from scipy import sparse

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

def build_grid():
    return np.unique(np.concatenate([
        [0.0, 0.02, 0.06, 0.12, 0.18, 0.24, 0.27],
        np.linspace(0.285, 0.395, 16),
        [0.44, 0.54, 0.68, 0.82, 0.92, 0.98, 0.998, 1.0]
    ]))

def svec_map(n):
    idx = {}; k = 0
    for j in range(n):
        for i in range(j + 1):
            idx[(i, j)] = k; k += 1
    return idx, k

def clarabel_certify_v2(lam, th, t0, p_lim, g, mode="Lfl", L_fl_fixed=None, delta_cap=None, Hc=None, add_rlt_prod=True):
    """
    Includes ALL valid quadratic RLT multipliers:
      - (p - x)*w(y) + (p - y)*w(x)                 [w >= 0]
      - (delta - h(x))*v(y) + (delta - h(y))*v(x)   [v >= 0, if delta_cap]
      - c_pd * ((p-x)*(d-h(y)) + (p-y)*(d-h(x)))    [c_pd >= 0, if delta_cap and add_rlt_prod]
      - c_pp * (p - x)*(p - y)                      [c_pp >= 0, always >= 0!] -> Wait: (p-x)(p-y) is already PSD rank-1!
      - For mode == "chi": also allow a >= 0 on (H - Hc) * ...? Wait:
        for H >= Hc, (H - Hc) >= 0, so we ONLY need L + L_fl*H - z*(H - Hc) >= 0 FOR ALL mu with H >= Hc!
        That means we CAN ALSO subtract u(y)*(h(x) - Hc) + u(x)*(h(y) - Hc) with u >= 0!!
        CHECK!! If H(mu) >= Hc, then <(h(x)-Hc)u(y) + (h(y)-Hc)u(x), mu x mu> = 2(H(mu)-Hc)<u, mu> >= 0!
        And if H(mu) < Hc, we ALREADY have L + L_fl*H >= 0 = z*(H(mu)-Hc)_+!
        OH!! MY!! GOD!! THAT'S WHY `chi` IN CLARABEL WAS PROBABLY LOOSER BEFORE — WE FORGOT THE `H >= Hc` RLT MULTIPLIER `u >= 0`!!
    """
    n = len(g)
    idx, m = svec_map(n)
    hx = h(g)
    psi = np.maximum(0.0, g - t0) * hx
    X = g[:, None]; Y = g[None, :]
    ux = X + Y - X * Y; mx = np.maximum(X, Y)
    R0 = h(ux)
    Rth = h(th * mx + (1.0 - th) * ux)

    use_P = (lam < 1.0 - 1e-12)
    use_v = (delta_cap is not None) or (mode == "chi")
    use_cpd = (delta_cap is not None) and add_rlt_prod
    off_P = 0
    off_S = m if use_P else 0
    off_phi = off_S + m
    off_w = off_phi + (n if use_P else 0)
    off_v = off_w + n
    off_cpd = off_v + (n if use_v else 0)
    off_z = off_cpd + (1 if use_cpd else 0)
    nvar = off_z + 1

    q = np.zeros(nvar)
    q[off_z] = 1.0 if mode == "Lfl" else -1.0

    rows = []; cols = []; vals = []; b_list = []
    row_idx = 0; cones = []; s2 = np.sqrt(2.0)

    if use_P:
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
            if use_P:
                rows.append(row_idx); cols.append(off_P + k); vals.append(-(1.0 - lam) * scale)
                if i == j:
                    rows.append(row_idx); cols.append(off_phi + i); vals.append(-2.0 * (1.0 - lam))
                else:
                    rows.append(row_idx); cols.append(off_phi + i); vals.append(-(1.0 - lam))
                    rows.append(row_idx); cols.append(off_phi + j); vals.append(-(1.0 - lam))
            rows.append(row_idx); cols.append(off_S + k); vals.append(scale)
            if i == j:
                rows.append(row_idx); cols.append(off_w + i); vals.append(2.0 * (p_lim - g[i]))
                if delta_cap is not None:
                    rows.append(row_idx); cols.append(off_v + i); vals.append(2.0 * (delta_cap - hx[i]))
                elif mode == "chi":
                    rows.append(row_idx); cols.append(off_v + i); vals.append(2.0 * (hx[i] - Hc))
            else:
                rows.append(row_idx); cols.append(off_w + j); vals.append(p_lim - g[i])
                rows.append(row_idx); cols.append(off_w + i); vals.append(p_lim - g[j])
                if delta_cap is not None:
                    rows.append(row_idx); cols.append(off_v + j); vals.append(delta_cap - hx[i])
                    rows.append(row_idx); cols.append(off_v + i); vals.append(delta_cap - hx[j])
                elif mode == "chi":
                    rows.append(row_idx); cols.append(off_v + j); vals.append(hx[i] - Hc)
                    rows.append(row_idx); cols.append(off_v + i); vals.append(hx[j] - Hc)
            if use_cpd:
                rows.append(row_idx); cols.append(off_cpd)
                vals.append((p_lim - g[i]) * (delta_cap - hx[j]) + (p_lim - g[j]) * (delta_cap - hx[i]))

            base_const = lam * R0[i, j] - 0.5 * (hx[i] + hx[j])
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

    n_nn = n + (n if use_v else 0) + (1 if use_cpd else 0)
    for col in range(off_w, off_z):
        rows.append(row_idx); cols.append(col); vals.append(-1.0); b_list.append(0.0); row_idx += 1
    cones.append(clarabel.NonnegativeConeT(n_nn))

    if use_P:
        for k in range(m):
            rows.append(row_idx); cols.append(off_P + k); vals.append(-1.0); b_list.append(0.0); row_idx += 1
        cones.append(clarabel.PSDTriangleConeT(n))

    for k in range(m):
        rows.append(row_idx); cols.append(off_S + k); vals.append(-1.0); b_list.append(0.0); row_idx += 1
    cones.append(clarabel.PSDTriangleConeT(n))

    P_quad = sparse.csc_matrix((nvar, nvar))
    A = sparse.csc_matrix((vals, (rows, cols)), shape=(row_idx, nvar))
    b = np.array(b_list, dtype=np.float64)

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = 1e-10
    settings.tol_gap_rel = 1e-10
    settings.tol_feas = 1e-10
    solver = clarabel.DefaultSolver(P_quad, q, A, b, cones, settings)
    sol = solver.solve()
    return float(sol.x[off_z]), str(sol.status)

g = build_grid()
p_test = 0.38320
print("=== V2 CLARABEL DIAGNOSTIC AT p = 0.38320 ===", flush=True)
for lam, th in [(0.822, 0.10604564474), (0.836, 0.160), (0.840, 0.170), (0.860, 0.10604564474)]:
    gt_no, _ = clarabel_certify_v2(lam, th, 0.33, p_test, g, mode="gt", delta_cap=0.35, add_rlt_prod=False)
    gt_yes, _ = clarabel_certify_v2(lam, th, 0.33, p_test, g, mode="gt", delta_cap=0.35, add_rlt_prod=True)
    print(f"  gt(.35) ({lam:.3f},{th:.3f}): no_cpd={gt_no:.5f} | with_cpd={gt_yes:.5f}", flush=True)

for lam, th, Hc in [(0.825, 0.220, 0.78), (0.830, 0.220, 0.85), (0.830, 0.220, 0.90)]:
    Lfl, _ = clarabel_certify_v2(lam, th, 0.33, p_test, g, mode="Lfl")
    chi_v2, st = clarabel_certify_v2(lam, th, 0.33, p_test, g, mode="chi", L_fl_fixed=Lfl + 1e-6, Hc=Hc)
    print(f"  chi ({lam:.3f},{th:.3f},Hc={Hc}): Lfl={Lfl:.5f}, chi_v2={chi_v2:.5f} ({st[:3]})", flush=True)
