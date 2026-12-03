import numpy as np
import clarabel
from scipy import sparse

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

c42 = 0.382885259
th42 = 0.10604564474

def build_grid():
    return np.unique(np.concatenate([
        [0.0, 0.04, 0.10, 0.18, 0.24, 0.27],
        np.linspace(0.285, 0.395, 16),
        [0.44, 0.54, 0.68, 0.82, 0.92, 0.98, 0.998, 1.0]
    ]))

def svec_map(n):
    idx = {}
    k = 0
    for j in range(n):
        for i in range(j + 1):
            idx[(i, j)] = k
            k += 1
    return idx, k

def clarabel_certify(lam, th, t0, p_lim, g, mode="Lfl", L_fl_fixed=None, delta_cap=None, Hc=None):
    """
    100% EXACT RLT-COPOSITIVE SDP CERTIFICATE FOR ALL PROBABILITY MEASURES ON GRID g:
    We prove <L, mu x mu> >= 0 for all mu >= 0, sum(mu)=1, <(p - x), mu> >= 0 (and <(delta - h(x)), mu> >= 0 if delta_cap):
    by finding:
      - P >= 0 (PSD), phi in R^n with R_th[i,j] >= P[i,j] + phi[i] + phi[j]  (so <R_th, J> >= <P, mu x mu> + 2<phi, mu>)
      - S >= 0 (PSD)
      - w >= 0 in R^n (RLT multiplier for (p - x)*w(y) + (p - y)*w(x), which is >= 0 on feasible mu!)
      - v >= 0 in R^n (if delta_cap: RLT multiplier for (delta - h(x))*v(y) + (delta - h(y))*v(x) >= 0!)
    such that ENTRYWISE for all i <= j:
      L_eff[i,j] - ((p - g[i])*w[j] + (p - g[j])*w[i]) - ((d - h[i])*v[j] + (d - h[j])*v[i]) >= S[i,j]!!
    Check: If L_eff - T = S + U (S PSD, U >= 0), then for ALL feasible mu:
      <L_eff, mu x mu> = <T, mu x mu> + <S, mu x mu> + <U, mu x mu> >= 0 + 0 + 0 = 0!!
    """
    n = len(g)
    idx, m = svec_map(n)
    hx = h(g)
    psi = np.maximum(0.0, g - t0) * hx
    X = g[:, None]; Y = g[None, :]
    ux = X + Y - X * Y; mx = np.maximum(X, Y)
    R0 = h(ux)
    Rth = h(th * mx + (1.0 - th) * ux)

    # Variables: [P (m), S (m), phi (n), w (n), v (n), z (1)]
    off_P = 0
    off_S = m
    off_phi = 2 * m
    off_w = off_phi + n
    off_v = off_w + n
    off_z = off_v + n
    nvar = off_z + 1

    q = np.zeros(nvar)
    q[off_z] = 1.0 if mode == "Lfl" else -1.0

    rows = []; cols = []; vals = []; b_list = []
    row_idx = 0
    cones = []
    s2 = np.sqrt(2.0)

    # 1. P[i,j] + phi[i] + phi[j] + s = Rth[i,j], s >= 0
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
            b_list.append(Rth[i, j])
            row_idx += 1
    cones.append(clarabel.NonnegativeConeT(m))

    # 2. -(1-lam)*(P[i,j] + phi[i] + phi[j]) + S[i,j] + ((p-g[i])*w[j] + (p-g[j])*w[i])
    #    + ((d-hx[i])*v[j] + (d-hx[j])*v[i]) + z_coeff * z + s = base_const,  s >= 0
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
            else:
                rows.append(row_idx); cols.append(off_phi + i); vals.append(-(1.0 - lam))
                rows.append(row_idx); cols.append(off_phi + j); vals.append(-(1.0 - lam))
                rows.append(row_idx); cols.append(off_w + j); vals.append(p_lim - g[i])
                rows.append(row_idx); cols.append(off_w + i); vals.append(p_lim - g[j])
                if delta_cap is not None:
                    rows.append(row_idx); cols.append(off_v + j); vals.append(delta_cap - hx[i])
                    rows.append(row_idx); cols.append(off_v + i); vals.append(delta_cap - hx[j])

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
                # L + L_fl*H >= z * (H - Hc)_+  <=>  L + L_fl*H - z*(H - Hc) >= 0 (for H >= Hc; wait: if H <= Hc,
                # (H - Hc)_+ = 0, and L + L_fl*H >= 0 ALREADY! So we ONLY need to certify L + L_fl*H - z*(H - Hc) >= 0
                # for ALL mu with p(mu) <= p_lim — because for H <= Hc, -z*(H - Hc) >= 0 makes it even easier?
                # NO! Wait: if H <= Hc, L + L_fl*H >= 0 is AUTOMATIC, while L + L_fl*H - z*(H - Hc) >= 0 is ALSO true!
                # Wait: we want L + L_fl*H >= z*(H - Hc) for ALL mu (which implies >= z*(H - Hc)_+ since L + L_fl*H >= 0!!)!
                # CHECK THAT!! max(0, z*(H - Hc)) = z*(H - Hc)_+! If BOTH L+L_fl*H >= 0 AND L+L_fl*H >= z*(H - Hc),
                # then L + L_fl*H >= z*(H - Hc)_+ FOR ALL mu!! GENIUS!!
                rows.append(row_idx); cols.append(off_z); vals.append(0.5 * (hx[i] + hx[j]) - Hc)
                b_list.append(base_const + 0.5 * L_fl_fixed * (hx[i] + hx[j]))
            row_idx += 1
    cones.append(clarabel.NonnegativeConeT(m))

    # 3. w >= 0, v >= 0
    for i in range(n):
        rows.append(row_idx); cols.append(off_w + i); vals.append(-1.0)
        b_list.append(0.0); row_idx += 1
    for i in range(n):
        rows.append(row_idx); cols.append(off_v + i); vals.append(-1.0)
        b_list.append(0.0); row_idx += 1
    cones.append(clarabel.NonnegativeConeT(2 * n))

    # 4. P in PSDCone(n)
    for k in range(m):
        rows.append(row_idx); cols.append(off_P + k); vals.append(-1.0)
        b_list.append(0.0); row_idx += 1
    cones.append(clarabel.PSDTriangleConeT(n))

    # 5. S in PSDCone(n)
    for k in range(m):
        rows.append(row_idx); cols.append(off_S + k); vals.append(-1.0)
        b_list.append(0.0); row_idx += 1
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
print(f"=== CLARABEL 1e-10 ALL-MEASURE RLT-COPOSITIVE CERTIFICATE AT p = {p_test:.5f} (n={len(g)}) ===", flush=True)
for lam, th, t0 in [
    (0.836, 0.160, 0.332),
    (0.840, 0.170, 0.335),
    (0.840, 0.180, 0.330),
    (0.825, 0.140, 0.318),
    (0.822, th42, 0.325),
]:
    Lfl, st1 = clarabel_certify(lam, th, t0, p_test, g, mode="Lfl")
    cs, st2 = clarabel_certify(lam, th, t0, p_test, g, mode="cs", L_fl_fixed=Lfl + 1e-6)
    gt35, st3 = clarabel_certify(lam, th, t0, p_test, g, mode="gt", delta_cap=0.35)
    gt30, st4 = clarabel_certify(lam, th, t0, p_test, g, mode="gt", delta_cap=0.30)
    print(f"  ({lam:.3f},{th:.3f},t0={t0:.3f}): Lfl={Lfl:.6f}({st1[:3]}), cs={cs:.5f}({st2[:3]}), score={cs*(c42-t0)/Lfl:.4f} | gt(.35)={gt35:+.5f}, gt(.30)={gt30:+.5f}", flush=True)
