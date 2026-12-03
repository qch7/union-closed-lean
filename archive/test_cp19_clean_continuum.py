import time
import numpy as np
from scipy import sparse
import clarabel

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 0.0) | (x >= 1.0), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

def build_basis_grid():
    # Compact K=46 basis grid: g[1]=1e-4, g[-2]=0.9999, linear bracket [0.46, 0.54]
    return np.unique(np.concatenate([
        [0.0, 1e-4, 0.001, 0.005, 0.015, 0.035, 0.065, 0.095, 0.12, 0.15, 0.185, 0.225, 0.26],
        np.linspace(0.28, 0.40, 19),
        [0.43, 0.46, 0.50, 0.54, 0.60, 0.68, 0.76, 0.84, 0.90, 0.95, 0.98, 0.995, 0.999, 0.9999, 1.0]
    ]))

def eval_piecewise_h_basis(x, g, lin_lo=0.46, lin_hi=0.54):
    x = np.asarray(x, dtype=np.float64)
    K = len(g)
    hg = h(g)
    hx = h(x)
    idx = np.searchsorted(g, x, side='right') - 1
    idx = np.clip(idx, 0, K - 2)
    g0 = g[idx]; g1 = g[idx + 1]
    h0 = hg[idx]; h1 = hg[idx + 1]
    use_h = (g1 <= lin_lo + 1e-12) | (g0 >= lin_hi - 1e-12)
    dh = np.where(use_h, h1 - h0, 1.0)
    t_h = np.where(use_h, (hx - h0) / dh, 0.0)
    t_x = (x - g0) / (g1 - g0)
    t = np.clip(np.where(use_h, t_h, t_x), 0.0, 1.0)
    E = np.zeros((len(x), K), dtype=np.float64)
    ar = np.arange(len(x))
    E[ar, idx] = 1.0 - t
    E[ar, idx + 1] = t
    return E, idx, 1.0 - t, t

def svec_map(K):
    idx = {}; k = 0
    for j in range(K):
        for i in range(j + 1):
            idx[(i, j)] = k; k += 1
    return idx, k

def unpack_sym(vec, K, idx):
    M = np.zeros((K, K), dtype=np.float64)
    s2 = np.sqrt(2.0)
    for j in range(K):
        for i in range(j + 1):
            val = vec[idx[(i, j)]] * (1.0 if i == j else (1.0 / s2))
            M[i, j] = val; M[j, i] = val
    return M

def eval_grid_G(lam, th, t0, p_lim, g, P, S, phi, w, v, mode, z, pts, L_fl_fixed=None, delta_cap=None, Hc=None):
    evP, VP = np.linalg.eigh(P); P_psd = (VP * np.maximum(evP, 0.0)) @ VP.T
    evS, VS = np.linalg.eigh(S); S_psd = (VS * np.maximum(evS, 0.0)) @ VS.T
    w_pos = np.maximum(w, 0.0); v_pos = np.maximum(v, 0.0)
    E, _, _, _ = eval_piecewise_h_basis(pts, g)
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
    return G1, G2

def solve_clean_continuum(lam, th, t0, p_lim, g, mode="Lfl", L_fl_fixed=None, delta_cap=None, Hc=None,
                          eps_g1=2e-6, eps_g2=2e-6, n_rounds=4, verbose=True):
    """
    Semi-infinite Clarabel SDP with:
    1. Gauge-fixed P[0,:]=0, S[0,:]=0, phi[0]=0 (NO loss of generality for P, phi! Wait: S[0,0]=0 is forced at (0,0) anyway,
       wait: don't force S[0,:]=0 for chi where G2(0,0)>0! Only gauge-fix P[0,:]=0? Even simpler: keep P, S free,
       and enforce exact analytic [0, g1]^2 linear slope constraint C_lin >= eps_lin!)
    2. Row scaling so tiny boundary rows never ill-condition Clarabel!
    """
    K = len(g)
    idx_map, m_psd = svec_map(K)
    s2 = np.sqrt(2.0)

    # Initial 2D pair set: all (g[i], g[j]) + midpoints (g[i]+g[i+1])/2 on diagonal & against g
    mids = 0.5 * (g[:-1] + g[1:])
    pair_list_1 = []
    pair_list_2 = []
    for i in range(K):
        for j in range(i, K):
            pair_list_1.append((g[i], g[j]))
            pair_list_2.append((g[i], g[j]))
    for a in mids:
        pair_list_1.append((a, a)); pair_list_2.append((a, a))
        for b in g:
            x, y = (a, b) if a <= b else (b, a)
            pair_list_1.append((x, y)); pair_list_2.append((x, y))

    scan_pts = np.unique(np.concatenate([
        [0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-5, 3e-5, 7e-5],
        np.linspace(0.0, 1.0, 400),
        1.0 - np.array([7e-5, 3e-5, 1e-5, 1e-6, 1e-8, 1e-10, 1e-12]),
        g, mids
    ]))

    use_v = (delta_cap is not None) or (mode == "chi")
    off_P = 0
    off_S = m_psd
    off_phi = 2 * m_psd
    off_w = off_phi + K
    off_v = off_w + K
    off_z = off_v + (K if use_v else 0)
    nvar = off_z + 1

    q = np.zeros(nvar)
    q[off_z] = 1.0 if mode == "Lfl" else -1.0

    def add_quad_terms(rows, cols, vals, r_idx, off_M, ex_i, ex_w, ey_i, ey_w, mult):
        acc = {}
        for ia, wa in zip(ex_i, ex_w):
            if wa == 0.0: continue
            for ib, wb in zip(ey_i, ey_w):
                if wb == 0.0: continue
                u, v_ = (ia, ib) if ia <= ib else (ib, ia)
                k = idx_map[(u, v_)]
                sc = 1.0 if u == v_ else (1.0 / s2)
                acc[k] = acc.get(k, 0.0) + mult * wa * wb * sc
        for k, val in acc.items():
            if abs(val) > 1e-16:
                rows.append(r_idx); cols.append(off_M + k); vals.append(val)

    def add_lin_terms(rows, cols, vals, r_idx, off_vec, ex_i, ex_w, ey_i, ey_w, mx, my):
        acc = {}
        for ia, wa in zip(ex_i, ex_w):
            if wa != 0.0 and mx != 0.0:
                acc[ia] = acc.get(ia, 0.0) + mx * wa
        for ib, wb in zip(ey_i, ey_w):
            if wb != 0.0 and my != 0.0:
                acc[ib] = acc.get(ib, 0.0) + my * wb
        for i_, val in acc.items():
            if abs(val) > 1e-16:
                rows.append(r_idx); cols.append(off_vec + i_); vals.append(val)

    g1 = float(g[1]); hg1 = float(h(g1))
    rho0_g1 = float(h(2.0 * g1 - g1 * g1) / (2.0 * hg1))
    rho_th_g1 = float(h(th * g1 + (1.0 - th) * (2.0 * g1 - g1 * g1)) / (2.0 * hg1))

    for rnd in range(n_rounds):
        p1 = np.unique(np.round(np.array(pair_list_1), 11), axis=0)
        p2 = np.unique(np.round(np.array(pair_list_2), 11), axis=0)

        rows = []; cols = []; vals = []; b_list = []
        row_idx = 0; cones = []

        # G1 constraints
        x1 = p1[:, 0]; y1 = p1[:, 1]
        _, ix1, wx0, wx1 = eval_piecewise_h_basis(x1, g)
        _, iy1, wy0, wy1 = eval_piecewise_h_basis(y1, g)
        hx1 = h(x1); hy1 = h(y1)
        u1 = x1 + y1 - x1 * y1; m1 = np.maximum(x1, y1)
        Rth1 = h(th * m1 + (1.0 - th) * u1)
        for r in range(len(p1)):
            ex_i = (int(ix1[r]), int(ix1[r] + 1)); ex_w = (float(wx0[r]), float(wx1[r]))
            ey_i = (int(iy1[r]), int(iy1[r] + 1)); ey_w = (float(wy0[r]), float(wy1[r]))
            havg = 0.5 * (hx1[r] + hy1[r])
            # Scale tiny rows gently up (by at most 50x) so Clarabel stays well-conditioned
            row_scale = 1.0 if havg >= 0.01 else (1.0 / max(havg, 2e-4)) * 0.01
            add_quad_terms(rows, cols, vals, row_idx, off_P, ex_i, ex_w, ey_i, ey_w, row_scale)
            add_lin_terms(rows, cols, vals, row_idx, off_phi, ex_i, ex_w, ey_i, ey_w, row_scale, row_scale)
            b_list.append(float(row_scale * (Rth1[r] - eps_g1 * havg)))
            row_idx += 1
        cones.append(clarabel.NonnegativeConeT(len(p1)))

        # G2 constraints
        x2 = p2[:, 0]; y2 = p2[:, 1]
        _, ix2, wx0, wx1 = eval_piecewise_h_basis(x2, g)
        _, iy2, wy0, wy1 = eval_piecewise_h_basis(y2, g)
        hx2 = h(x2); hy2 = h(y2)
        psi_x2 = np.maximum(0.0, x2 - t0) * hx2
        psi_y2 = np.maximum(0.0, y2 - t0) * hy2
        R02 = h(x2 + y2 - x2 * y2)
        for r in range(len(p2)):
            ex_i = (int(ix2[r]), int(ix2[r] + 1)); ex_w = (float(wx0[r]), float(wx1[r]))
            ey_i = (int(iy2[r]), int(iy2[r] + 1)); ey_w = (float(wy0[r]), float(wy1[r]))
            havg = 0.5 * (hx2[r] + hy2[r])
            rs = 1.0 if havg >= 0.01 else (1.0 / max(havg, 2e-4)) * 0.01
            add_quad_terms(rows, cols, vals, row_idx, off_P, ex_i, ex_w, ey_i, ey_w, -(1.0 - lam) * rs)
            add_lin_terms(rows, cols, vals, row_idx, off_phi, ex_i, ex_w, ey_i, ey_w, -(1.0 - lam) * rs, -(1.0 - lam) * rs)
            add_quad_terms(rows, cols, vals, row_idx, off_S, ex_i, ex_w, ey_i, ey_w, rs)
            add_lin_terms(rows, cols, vals, row_idx, off_w, ex_i, ex_w, ey_i, ey_w, rs * float(p_lim - y2[r]), rs * float(p_lim - x2[r]))
            if delta_cap is not None:
                add_lin_terms(rows, cols, vals, row_idx, off_v, ex_i, ex_w, ey_i, ey_w,
                              rs * float(delta_cap - hy2[r]), rs * float(delta_cap - hx2[r]))
            elif mode == "chi":
                add_lin_terms(rows, cols, vals, row_idx, off_v, ex_i, ex_w, ey_i, ey_w,
                              rs * float(hy2[r] - Hc), rs * float(hx2[r] - Hc))

            base_c = float(lam * R02[r] - havg - eps_g2 * havg)
            if mode == "Lfl":
                if havg > 0.0:
                    rows.append(row_idx); cols.append(off_z); vals.append(float(-rs * havg))
                b_list.append(float(rs * base_c))
            elif mode == "cs":
                pavg = 0.5 * (psi_x2[r] + psi_y2[r])
                if pavg > 0.0:
                    rows.append(row_idx); cols.append(off_z); vals.append(float(rs * pavg))
                b_list.append(float(rs * (base_c + L_fl_fixed * havg)))
            elif mode == "gt":
                if havg > 0.0:
                    rows.append(row_idx); cols.append(off_z); vals.append(float(rs * havg))
                b_list.append(float(rs * base_c))
            elif mode == "chi":
                zcoef = float(havg - Hc)
                if abs(zcoef) > 1e-16:
                    rows.append(row_idx); cols.append(off_z); vals.append(float(rs * zcoef))
                b_list.append(float(rs * (base_c + L_fl_fixed * havg)))
            row_idx += 1

        # ADD ANALYTIC [0, g1]^2 LINEAR SLOPE CONSTRAINT FOR G2!!
        # On [0, g1]^2 (when P_tilde = P - P0 - P0^T + P00, phi_tilde_1 = phi_1 + P_01 - 0.5 P_00, and w_0 = 0):
        # We require: (lam*rho0_g1 - 0.5)*hg1 + (1-lam)*(phi_1 + P_01 - 0.5*P_00) - (S_01 - 0.5*S_00)?
        # Exact general formula (without assuming S_00=0 or w_0=0, just expanding G2(x,y) at (t_x, t_y) in [0,1]^2):
        # G2(x, y) = G2(0,0) + (t_x + t_y) * C_lin + t_x*t_y * C_quad + ...
        # Where d/dt_x [P(x,0)+phi(x)+phi(0)] = (P_01 - P_00) + (phi_1 - phi_0)
        # Wait: exact Taylor in (t_x, t_y) of P(x,y)+phi(x)+phi(y):
        #   const: P_00 + 2*phi_0
        #   linear (t_x + t_y): (P_01 - P_00) + (phi_1 - phi_0)
        #   quad (t_x * t_y): P_11 - 2*P_01 + P_00
        # And for S(x,y): const S_00, linear (S_01 - S_00), quad (S_11 - 2*S_01 + S_00)
        # And for (p_lim - x)*w(y) + (p_lim - y)*w(x) <= p_lim*(w(x)+w(y)) = 2*p_lim*w_0 + (t_x+t_y)*p_lim*(w_1 - w_0)
        # For v-term in gt: (delta - hx)*v(y) + (delta - hy)*v(x) <= delta*(v(x)+v(y)) = 2*delta*v_0 + (t_x+t_y)*delta*(v_1 - v_0)
        # Require C_lin >= eps_g2 * hg1!! (Normalized by 1/hg1!)
        inv_h1 = 1.0 / hg1
        # -(1-lam)*((P_01 - P_00) + (phi_1 - phi_0)) + (S_01 - S_00) + p_lim*(w_1 - w_0) + v_lin + z_lin <= (lam*rho0_g1 - 0.5 - eps_g2)*hg1 + Lfl_term
        # Let's add it as one more NonnegativeConeT row!
        rows.append(row_idx); cols.append(off_P + idx_map[(0, 1)]); vals.append(-(1.0 - lam) * (1.0 / s2) * inv_h1)
        rows.append(row_idx); cols.append(off_P + idx_map[(0, 0)]); vals.append(+(1.0 - lam) * 1.0 * inv_h1)
        rows.append(row_idx); cols.append(off_phi + 1); vals.append(-(1.0 - lam) * inv_h1)
        rows.append(row_idx); cols.append(off_phi + 0); vals.append(+(1.0 - lam) * inv_h1)
        rows.append(row_idx); cols.append(off_S + idx_map[(0, 1)]); vals.append(+(1.0 / s2) * inv_h1)
        rows.append(row_idx); cols.append(off_S + idx_map[(0, 0)]); vals.append(-1.0 * inv_h1)
        rows.append(row_idx); cols.append(off_w + 1); vals.append(p_lim * inv_h1)
        rows.append(row_idx); cols.append(off_w + 0); vals.append(-p_lim * inv_h1)
        if delta_cap is not None:
            rows.append(row_idx); cols.append(off_v + 1); vals.append(delta_cap * inv_h1)
            rows.append(row_idx); cols.append(off_v + 0); vals.append(-delta_cap * inv_h1)
        elif mode == "chi":
            rows.append(row_idx); cols.append(off_v + 1); vals.append(-Hc * inv_h1)
            rows.append(row_idx); cols.append(off_v + 0); vals.append(+(Hc + hg1) * inv_h1)  # conservative!
        rhs_lin = (lam * rho0_g1 - 0.5 - 2.0 * eps_g2)
        if mode == "Lfl":
            rows.append(row_idx); cols.append(off_z); vals.append(-0.5)
            b_list.append(float(rhs_lin))
        elif mode == "cs":
            # psi(x) = 0 on [0, g1] since g1 < t0!
            b_list.append(float(rhs_lin + 0.5 * L_fl_fixed))
        elif mode == "gt":
            rows.append(row_idx); cols.append(off_z); vals.append(0.5)
            b_list.append(float(rhs_lin))
        elif mode == "chi":
            rows.append(row_idx); cols.append(off_z); vals.append(0.5)
            b_list.append(float(rhs_lin + 0.5 * L_fl_fixed))
        row_idx += 1
        cones.append(clarabel.NonnegativeConeT(len(p2) + 1))

        # w >= 0, v >= 0
        for col in range(off_w, off_z):
            rows.append(row_idx); cols.append(col); vals.append(-1.0); b_list.append(0.0); row_idx += 1
        cones.append(clarabel.NonnegativeConeT(off_z - off_w))

        # P >= 0, S >= 0
        for k in range(m_psd):
            rows.append(row_idx); cols.append(off_P + k); vals.append(-1.0); b_list.append(0.0); row_idx += 1
        cones.append(clarabel.PSDTriangleConeT(K))
        for k in range(m_psd):
            rows.append(row_idx); cols.append(off_S + k); vals.append(-1.0); b_list.append(0.0); row_idx += 1
        cones.append(clarabel.PSDTriangleConeT(K))

        P_quad = sparse.csc_matrix((nvar, nvar))
        A = sparse.csc_matrix((vals, (rows, cols)), shape=(row_idx, nvar))
        b = np.array(b_list, dtype=np.float64)
        settings = clarabel.DefaultSettings(); settings.verbose = False
        settings.tol_gap_abs = 1e-10; settings.tol_gap_rel = 1e-10; settings.tol_feas = 1e-10
        sol = clarabel.DefaultSolver(P_quad, q, A, b, cones, settings).solve()
        P_mat = unpack_sym(sol.x[off_P:off_P+m_psd], K, idx_map)
        S_mat = unpack_sym(sol.x[off_S:off_S+m_psd], K, idx_map)
        phi_v = np.array(sol.x[off_phi:off_phi+K])
        w_v = np.array(sol.x[off_w:off_w+K])
        v_v = np.array(sol.x[off_v:off_v+K]) if use_v else np.zeros(K)
        z_val = float(sol.x[off_z])

        G1, G2 = eval_grid_G(lam, th, t0, p_lim, g, P_mat, S_mat, phi_v, w_v, v_v,
                             mode, z_val, scan_pts, L_fl_fixed, delta_cap, Hc)
        i1 = np.unravel_index(np.argmin(G1), G1.shape)
        i2 = np.unravel_index(np.argmin(G2), G2.shape)
        min1 = float(G1[i1]); min2 = float(G2[i2])
        if verbose:
            print(f"    rnd {rnd} (|p1|={len(p1)},|p2|={len(p2)}): z={z_val:.7f} ({str(sol.status)[:3]}) | "
                  f"min G1={min1:+.3e}@({scan_pts[i1[0]]:.5f},{scan_pts[i1[1]]:.5f}) | "
                  f"min G2={min2:+.3e}@({scan_pts[i2[0]]:.5f},{scan_pts[i2[1]]:.5f})", flush=True)

        if min1 >= -1e-10 and min2 >= -1e-10:
            break

        # Add worst violated points (only with coordinates >= 1e-4 or == 0 so no ill-conditioning!)
        added = 0
        if min1 < -1e-10:
            tri = np.triu_indices(len(scan_pts))
            vals1 = G1[tri]
            bad = np.where(vals1 < -1e-10)[0]
            order = bad[np.argsort(vals1[bad])[:120]]
            for idx_b in order:
                x_, y_ = float(scan_pts[tri[0][idx_b]]), float(scan_pts[tri[1][idx_b]])
                if (x_ == 0.0 or x_ >= 1e-5) and (y_ == 0.0 or y_ >= 1e-5):
                    pair_list_1.append((x_, y_)); added += 1
        if min2 < -1e-10:
            tri = np.triu_indices(len(scan_pts))
            vals2 = G2[tri]
            bad = np.where(vals2 < -1e-10)[0]
            order = bad[np.argsort(vals2[bad])[:120]]
            for idx_b in order:
                x_, y_ = float(scan_pts[tri[0][idx_b]]), float(scan_pts[tri[1][idx_b]])
                if (x_ == 0.0 or x_ >= 1e-5) and (y_ == 0.0 or y_ >= 1e-5):
                    pair_list_2.append((x_, y_)); added += 1
        if added == 0:
            break

    return z_val, str(sol.status), P_mat, S_mat, phi_v, w_v, v_v, min1, min2

t0_all = time.time()
g = build_basis_grid()
p_test = 0.383190
lam, th, t0 = 0.836, 0.160, 0.332
print(f"=== CLEAN CONTINUUM SDP WITH ANALYTIC [0,g1]^2 SLOPE AT p={p_test:.6f} (K={len(g)}) ===", flush=True)

print("\n[1] L_fl:")
Lfl, st, P, S, phi, w, v, m1, m2 = solve_clean_continuum(lam, th, t0, p_test, g, mode="Lfl")

Lfl_cert = Lfl + 3e-6
print(f"\n[2] cs (L_fl_fixed={Lfl_cert:.6f}):")
cs, st, P, S, phi, w, v, m1, m2 = solve_clean_continuum(lam, th, t0, p_test, g, mode="cs", L_fl_fixed=Lfl_cert)

print(f"\n[3] gt (delta=0.29):")
gt, st, P, S, phi, w, v, m1, m2 = solve_clean_continuum(lam, th, t0, p_test, g, mode="gt", delta_cap=0.29)

print(f"\n[4] chi (Hc=0.88, L_fl_fixed={Lfl_cert:.6f}):")
chi, st, P, S, phi, w, v, m1, m2 = solve_clean_continuum(lam, th, t0, p_test, g, mode="chi", L_fl_fixed=Lfl_cert, Hc=0.88)

print(f"\nALL 4 DONE IN {time.time()-t0_all:.1f}s! Lfl={Lfl:.6f}, cs={cs:.5f}, gt={gt:.5f}, chi={chi:.5f}", flush=True)
