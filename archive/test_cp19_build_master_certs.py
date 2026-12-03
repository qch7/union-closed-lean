import time
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
import clarabel

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 0.0) | (x >= 1.0), 0.0, -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

c42 = 0.382885259

def build_master_grid(t0=0.332):
    # Clean K=47 basis grid with t0=0.332 EXACTLY in grid, g[1]=0.002, linear bracket [0.46, 0.54], g[-2]=0.999
    pts = np.concatenate([
        [0.0, 0.002, 0.01, 0.03, 0.06, 0.09, 0.115, 0.145, 0.18, 0.215, 0.245, 0.27],
        np.linspace(0.286, 0.406, 17),
        [t0, 0.416, 0.435, 0.46, 0.50, 0.54, 0.60, 0.68, 0.76, 0.84, 0.90, 0.95, 0.98, 0.995, 0.999, 1.0]
    ])
    return np.unique(np.round(pts, 10))

def eval_leftsqrt_basis(x, g, lin_lo=0.46, lin_hi=0.54):
    x = np.asarray(x, dtype=np.float64)
    K = len(g)
    hg = h(g); hx = h(x)
    idx = np.clip(np.searchsorted(g, x, side='right') - 1, 0, K - 2)
    g0 = g[idx]; g1 = g[idx + 1]
    h0 = hg[idx]; h1 = hg[idx + 1]
    use_h = (g1 <= lin_lo + 1e-12) | (g0 >= lin_hi - 1e-12)
    dh = np.where(use_h, h1 - h0, 1.0)
    t_lin = np.clip(np.where(use_h, (hx - h0) / dh, (x - g0) / (g1 - g0)), 0.0, 1.0)
    t_psd = t_lin.copy()
    m0 = (idx == 0)
    t_psd[m0] = np.sqrt(t_lin[m0])
    ar = np.arange(len(x))
    E_lin = np.zeros((len(x), K), dtype=np.float64)
    E_lin[ar, idx] = 1.0 - t_lin; E_lin[ar, idx + 1] = t_lin
    E_psd = np.zeros((len(x), K), dtype=np.float64)
    E_psd[ar, idx] = 1.0 - t_psd; E_psd[ar, idx + 1] = t_psd
    return idx, 1.0 - t_lin, t_lin, 1.0 - t_psd, t_psd, E_lin, E_psd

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

def eval_G_on_pts(lam, th, t0, p_lim, g, P_psd, S_psd, phi, w_pos, v_pos, mode, z, pts,
                  L_fl_fixed=None, delta_cap=None, Hc=None):
    _, _, _, _, _, E_lin, E_psd = eval_leftsqrt_basis(pts, g)
    P_xy = E_psd @ P_psd @ E_psd.T
    S_xy = E_psd @ S_psd @ E_psd.T
    phi_x = E_lin @ phi
    w_x = E_lin @ w_pos
    v_x = E_lin @ v_pos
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

def solve_cert(lam, th, t0, p_lim, g, mode="Lfl", L_fl_fixed=None, delta_cap=None, Hc=None,
               eps_g1=3e-6, eps_g2=3e-6, n_rounds=6):
    K = len(g)
    Km1 = K - 1
    idxP, mP = svec_map(Km1)
    # For Lfl, cs, gt: S[0,:]=0 is also forced naturally at (0,0), so keeping S on 1..K-1 makes [0, g1]^2 trivial!
    # For chi: G2(0,0) > 0, so keep S full KxK!
    S_zero0 = (mode != "chi")
    nS = Km1 if S_zero0 else K
    idxS, mS = svec_map(nS)
    s2 = np.sqrt(2.0)

    mids = 0.5 * (g[:-1] + g[1:])
    pair_list_1 = [(float(g[i]), float(g[j])) for i in range(K) for j in range(i, K)]
    pair_list_2 = list(pair_list_1)
    for a in mids:
        pair_list_1.append((float(a), float(a)))
        pair_list_2.append((float(a), float(a)))

    scan_pts = np.unique(np.concatenate([
        [0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 5e-4, 1e-3],
        np.linspace(0.0, 1.0, 450),
        1.0 - np.array([1e-3, 5e-4, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10, 1e-12]),
        g, mids
    ]))

    use_v = (delta_cap is not None) or (mode == "chi")
    off_P = 0
    off_S = mP
    off_phi = mP + mS
    off_w = off_phi + Km1
    off_v = off_w + K
    off_z = off_v + (K if use_v else 0)
    nvar = off_z + 1

    q = np.zeros(nvar)
    q[off_z] = 1.0 if mode == "Lfl" else -1.0

    def add_quad_sub(rows, cols, vals, r_idx, off_M, idxM, drop0, ex_i, ex_w, ey_i, ey_w, mult):
        acc = {}
        for ia, wa in zip(ex_i, ex_w):
            if (drop0 and ia == 0) or wa == 0.0: continue
            for ib, wb in zip(ey_i, ey_w):
                if (drop0 and ib == 0) or wb == 0.0: continue
                a = ia - 1 if drop0 else ia
                b = ib - 1 if drop0 else ib
                u, v_ = (a, b) if a <= b else (b, a)
                k = idxM[(u, v_)]
                sc = 1.0 if u == v_ else (1.0 / s2)
                acc[k] = acc.get(k, 0.0) + mult * wa * wb * sc
        for k, val in acc.items():
            if abs(val) > 1e-16:
                rows.append(r_idx); cols.append(off_M + k); vals.append(val)

    def add_lin_phi(rows, cols, vals, r_idx, ex_i, ex_w, ey_i, ey_w, mult):
        acc = {}
        for ia, wa in zip(ex_i, ex_w):
            if ia > 0 and wa != 0.0: acc[ia - 1] = acc.get(ia - 1, 0.0) + mult * wa
        for ib, wb in zip(ey_i, ey_w):
            if ib > 0 and wb != 0.0: acc[ib - 1] = acc.get(ib - 1, 0.0) + mult * wb
        for i_, val in acc.items():
            if abs(val) > 1e-16:
                rows.append(r_idx); cols.append(off_phi + i_); vals.append(val)

    def add_lin_vec(rows, cols, vals, r_idx, off_vec, ex_i, ex_w, ey_i, ey_w, mx, my):
        acc = {}
        for ia, wa in zip(ex_i, ex_w):
            if wa != 0.0 and mx != 0.0: acc[ia] = acc.get(ia, 0.0) + mx * wa
        for ib, wb in zip(ey_i, ey_w):
            if wb != 0.0 and my != 0.0: acc[ib] = acc.get(ib, 0.0) + my * wb
        for i_, val in acc.items():
            if abs(val) > 1e-16:
                rows.append(r_idx); cols.append(off_vec + i_); vals.append(val)

    for rnd in range(n_rounds):
        p1 = np.unique(np.round(np.array(pair_list_1), 11), axis=0)
        p2 = np.unique(np.round(np.array(pair_list_2), 11), axis=0)

        rows = []; cols = []; vals = []; b_list = []
        row_idx = 0; cones = []

        x1 = p1[:, 0]; y1 = p1[:, 1]
        ix1, lx0, lx1, px0, px1, _, _ = eval_leftsqrt_basis(x1, g)
        iy1, ly0, ly1, py0, py1, _, _ = eval_leftsqrt_basis(y1, g)
        hx1 = h(x1); hy1 = h(y1)
        Rth1 = h(th * np.maximum(x1, y1) + (1.0 - th) * (x1 + y1 - x1 * y1))
        for r in range(len(p1)):
            ex_i = (int(ix1[r]), int(ix1[r] + 1)); ey_i = (int(iy1[r]), int(iy1[r] + 1))
            add_quad_sub(rows, cols, vals, row_idx, off_P, idxP, True, ex_i, (float(px0[r]), float(px1[r])),
                         ey_i, (float(py0[r]), float(py1[r])), 1.0)
            add_lin_phi(rows, cols, vals, row_idx, ex_i, (float(lx0[r]), float(lx1[r])),
                        ey_i, (float(ly0[r]), float(ly1[r])), 1.0)
            havg = 0.5 * (hx1[r] + hy1[r])
            b_list.append(float(Rth1[r] - eps_g1 * havg))
            row_idx += 1
        cones.append(clarabel.NonnegativeConeT(len(p1)))

        x2 = p2[:, 0]; y2 = p2[:, 1]
        ix2, lx0, lx1, px0, px1, _, _ = eval_leftsqrt_basis(x2, g)
        iy2, ly0, ly1, py0, py1, _, _ = eval_leftsqrt_basis(y2, g)
        hx2 = h(x2); hy2 = h(y2)
        psi_x2 = np.maximum(0.0, x2 - t0) * hx2
        psi_y2 = np.maximum(0.0, y2 - t0) * hy2
        R02 = h(x2 + y2 - x2 * y2)
        for r in range(len(p2)):
            ex_i = (int(ix2[r]), int(ix2[r] + 1)); ey_i = (int(iy2[r]), int(iy2[r] + 1))
            ex_l = (float(lx0[r]), float(lx1[r])); ey_l = (float(ly0[r]), float(ly1[r]))
            ex_p = (float(px0[r]), float(px1[r])); ey_p = (float(py0[r]), float(py1[r]))
            add_quad_sub(rows, cols, vals, row_idx, off_P, idxP, True, ex_i, ex_p, ey_i, ey_p, -(1.0 - lam))
            add_lin_phi(rows, cols, vals, row_idx, ex_i, ex_l, ey_i, ey_l, -(1.0 - lam))
            add_quad_sub(rows, cols, vals, row_idx, off_S, idxS, S_zero0, ex_i, ex_p, ey_i, ey_p, 1.0)
            add_lin_vec(rows, cols, vals, row_idx, off_w, ex_i, ex_l, ey_i, ey_l,
                        float(p_lim - y2[r]), float(p_lim - x2[r]))
            if delta_cap is not None:
                add_lin_vec(rows, cols, vals, row_idx, off_v, ex_i, ex_l, ey_i, ey_l,
                            float(delta_cap - hy2[r]), float(delta_cap - hx2[r]))
            elif mode == "chi":
                add_lin_vec(rows, cols, vals, row_idx, off_v, ex_i, ex_l, ey_i, ey_l,
                            float(hy2[r] - Hc), float(hx2[r] - Hc))

            havg = 0.5 * (hx2[r] + hy2[r])
            base_c = float(lam * R02[r] - havg - eps_g2 * havg)
            if mode == "Lfl":
                if havg > 0.0: rows.append(row_idx); cols.append(off_z); vals.append(float(-havg))
                b_list.append(base_c)
            elif mode == "cs":
                pavg = 0.5 * (psi_x2[r] + psi_y2[r])
                if pavg > 0.0: rows.append(row_idx); cols.append(off_z); vals.append(float(pavg))
                b_list.append(float(base_c + L_fl_fixed * havg))
            elif mode == "gt":
                if havg > 0.0: rows.append(row_idx); cols.append(off_z); vals.append(float(havg))
                b_list.append(base_c)
            elif mode == "chi":
                zcoef = float(havg - Hc)
                if abs(zcoef) > 1e-16: rows.append(row_idx); cols.append(off_z); vals.append(zcoef)
                b_list.append(float(base_c + L_fl_fixed * havg))
            row_idx += 1
        cones.append(clarabel.NonnegativeConeT(len(p2)))

        for col in range(off_w, off_z):
            rows.append(row_idx); cols.append(col); vals.append(-1.0); b_list.append(0.0); row_idx += 1
        cones.append(clarabel.NonnegativeConeT(off_z - off_w))

        for k in range(mP):
            rows.append(row_idx); cols.append(off_P + k); vals.append(-1.0); b_list.append(0.0); row_idx += 1
        cones.append(clarabel.PSDTriangleConeT(Km1))
        for k in range(mS):
            rows.append(row_idx); cols.append(off_S + k); vals.append(-1.0); b_list.append(0.0); row_idx += 1
        cones.append(clarabel.PSDTriangleConeT(nS))

        st = clarabel.DefaultSettings(); st.verbose = False
        st.tol_gap_abs = 1e-10; st.tol_gap_rel = 1e-10; st.tol_feas = 1e-10
        sol = clarabel.DefaultSolver(sparse.csc_matrix((nvar, nvar)), q,
                                     sparse.csc_matrix((vals, (rows, cols)), shape=(row_idx, nvar)),
                                     np.array(b_list), cones, st).solve()

        P_sub = unpack_sym(sol.x[off_P:off_P+mP], Km1, idxP)
        evP, VP = np.linalg.eigh(P_sub); P_full = np.zeros((K, K))
        P_full[1:, 1:] = (VP * np.maximum(evP, 0.0)) @ VP.T
        S_raw = unpack_sym(sol.x[off_S:off_S+mS], nS, idxS)
        evS, VS = np.linalg.eigh(S_raw); S_psd_sub = (VS * np.maximum(evS, 0.0)) @ VS.T
        if S_zero0:
            S_full = np.zeros((K, K)); S_full[1:, 1:] = S_psd_sub
        else:
            S_full = S_psd_sub
        phi_full = np.zeros(K); phi_full[1:] = sol.x[off_phi:off_phi+Km1]
        w_pos = np.maximum(sol.x[off_w:off_w+K], 0.0)
        v_pos = np.maximum(sol.x[off_v:off_v+K], 0.0) if use_v else np.zeros(K)
        z_val = float(sol.x[off_z])

        G1, G2 = eval_G_on_pts(lam, th, t0, p_lim, g, P_full, S_full, phi_full, w_pos, v_pos,
                               mode, z_val, scan_pts, L_fl_fixed, delta_cap, Hc)
        min1 = float(G1.min()); min2 = float(G2.min())

        if min1 >= -1e-9 and min2 >= -1e-9:
            break

        added = 0
        tri = np.triu_indices(len(scan_pts))
        if min1 < -1e-9:
            vals1 = G1[tri]; bad = np.where(vals1 < -1e-9)[0]
            for idx_b in bad[np.argsort(vals1[bad])[:120]]:
                x_, y_ = float(scan_pts[tri[0][idx_b]]), float(scan_pts[tri[1][idx_b]])
                if (x_ == 0.0 or x_ >= 1e-5) and (y_ == 0.0 or y_ >= 1e-5):
                    pair_list_1.append((x_, y_)); added += 1
        if min2 < -1e-9:
            vals2 = G2[tri]; bad = np.where(vals2 < -1e-9)[0]
            for idx_b in bad[np.argsort(vals2[bad])[:150]]:
                x_, y_ = float(scan_pts[tri[0][idx_b]]), float(scan_pts[tri[1][idx_b]])
                if (x_ == 0.0 or x_ >= 1e-5) and (y_ == 0.0 or y_ >= 1e-5):
                    pair_list_2.append((x_, y_)); added += 1
        if added == 0:
            break

    return dict(z=z_val, status=str(sol.status), min1=min1, min2=min2, rnd=rnd,
                P=P_full, S=S_full, phi=phi_full, w=w_pos, v=v_pos)

def solve_lp_exact_N(A_cfgs, B_cfgs, delta, p_lim, N):
    """Exact finite-N LP for integer N >= 1!"""
    H_max = float(h(p_lim))
    nA = len(A_cfgs); nB = len(B_cfgs)
    idx_B = N + (nA + nB) * N
    idx_t = idx_B + 1
    nvar = idx_t + 1
    c = np.zeros(nvar); c[idx_t] = 1.0
    A_ub = []; b_ub = []

    # Monotonicity h_k >= h_{k+1}
    for k in range(N - 1):
        row = np.zeros(nvar); row[k] = -1.0; row[k + 1] = 1.0
        A_ub.append(row); b_ub.append(0.0)
    # h_bar >= delta
    row = np.zeros(nvar); row[:N] = -1.0 / N
    A_ub.append(row); b_ub.append(-delta)

    # Exact Bernoulli-NWF for all m in 1..N-1, k in 1..N-1 (sample k if N large)
    ks = range(1, N) if N <= 60 else np.unique(np.round(np.linspace(1, N - 1, 45)).astype(int))
    for m in range(1, N):
        y = m / float(N)
        for k in ks:
            x = k / float(N)
            coeff = 1.0 - (1.0 - x) ** (1.0 / y)
            row = np.zeros(nvar); row[:N] = -1.0 / N; row[:m] += coeff / N
            A_ub.append(row); b_ub.append(-(1.0 - x) * delta)

    # A inequalities
    for ia, (Lfl, cs, gt, t0) in enumerate(A_cfgs):
        off = N + ia * N; d_t = c42 - t0
        for k in range(N):
            row = np.zeros(nvar); row[k:N] = d_t / (N - k); row[off + k] = -1.0
            row[idx_B] = -(1.0 - c42) * N / (N - k)
            A_ub.append(row); b_ub.append(0.0)
        row = np.zeros(nvar); row[:N] = -Lfl / N; row[off:off+N] = cs / N; row[idx_B] = gt; row[idx_t] = -1.0
        A_ub.append(row); b_ub.append(0.0)

    # B inequalities
    for ib, (Lfl, chi, gt, Hc) in enumerate(B_cfgs):
        off = N + nA * N + ib * N
        for k in range(N):
            row = np.zeros(nvar); row[k] = 1.0; row[off + k] = -1.0
            A_ub.append(row); b_ub.append(Hc)
        row = np.zeros(nvar); row[:N] = -Lfl / N; row[off:off+N] = chi / N; row[idx_B] = gt; row[idx_t] = -1.0
        A_ub.append(row); b_ub.append(0.0)

    bounds = [(0.0, H_max)] * N + [(0.0, None)] * ((nA + nB) * N + 1) + [(None, None)]
    res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=bounds, method='highs')
    duals = -res.ineqlin.marginals[-(nA + nB):] if res.success else None
    return float(res.fun) if res.success else -1e9, duals

t_start = time.time()
lam, th, t0 = 0.836, 0.160, 0.332
g = build_master_grid(t0=t0)
delta = 0.29

for p_test in [0.383190, 0.383195]:
    print(f"\n================ TESTING CONTINUUM CERTS AT p = {p_test:.6f} (K={len(g)}) ================", flush=True)
    c_Lfl = solve_cert(lam, th, t0, p_test, g, mode="Lfl", eps_g1=4e-6, eps_g2=4e-6)
    print(f"  Lfl:     {c_Lfl['z']:.7f} ({c_Lfl['status'][:3]}, r={c_Lfl['rnd']}) | minG1={c_Lfl['min1']:+.2e}, minG2={c_Lfl['min2']:+.2e}", flush=True)
    Lfl_use = c_Lfl['z'] + 2e-6
    c_cs = solve_cert(lam, th, t0, p_test, g, mode="cs", L_fl_fixed=Lfl_use, eps_g1=4e-6, eps_g2=4e-6)
    print(f"  cs:      {c_cs['z']:.6f} ({c_cs['status'][:3]}, r={c_cs['rnd']}) | minG1={c_cs['min1']:+.2e}, minG2={c_cs['min2']:+.2e}", flush=True)
    c_gt = solve_cert(lam, th, t0, p_test, g, mode="gt", delta_cap=delta, eps_g1=4e-6, eps_g2=4e-6)
    print(f"  gt(.29): {c_gt['z']:.6f} ({c_gt['status'][:3]}, r={c_gt['rnd']}) | minG1={c_gt['min1']:+.2e}, minG2={c_gt['min2']:+.2e}", flush=True)

    chis = {}
    for Hc in [0.80, 0.84, 0.88, 0.92]:
        cc = solve_cert(lam, th, t0, p_test, g, mode="chi", L_fl_fixed=Lfl_use, Hc=Hc, eps_g1=4e-6, eps_g2=4e-6)
        chis[Hc] = cc
        print(f"  chi({Hc:.2f}): {cc['z']:.6f} ({cc['status'][:3]}, r={cc['rnd']}) | minG1={cc['min1']:+.2e}, minG2={cc['min2']:+.2e}", flush=True)

    # Check LP margin for N = 1, 2, 5, 10, 25, 50, 100!
    A_cfgs = [(Lfl_use, c_cs['z'] - 1e-5, c_gt['z'] - 1e-5, t0)]
    B_cfgs = [(Lfl_use, chis[Hc]['z'] - 1e-5, c_gt['z'] - 1e-5, Hc) for Hc in [0.80, 0.84, 0.88, 0.92]]
    print("  LP margins across N:", flush=True)
    for N in [1, 2, 3, 5, 10, 20, 50, 100]:
        val, duals = solve_lp_exact_N(A_cfgs, B_cfgs, delta, p_test, N)
        print(f"    N={N:3d}: min_max_LHS = {val:+.7f} | duals(A, B80, B84, B88, B92) = {np.round(duals, 4)}", flush=True)

    # Also test minimal subset of B_cfgs!
    for sub_name, sub_Hcs in [("only 0.84,0.88", [0.84, 0.88]), ("only 0.80,0.88", [0.80, 0.88]), ("only 0.84,0.88,0.92", [0.84, 0.88, 0.92])]:
        B_sub = [(Lfl_use, chis[Hc]['z'] - 1e-5, c_gt['z'] - 1e-5, Hc) for Hc in sub_Hcs]
        val, duals = solve_lp_exact_N(A_cfgs, B_sub, delta, p_test, 100)
        print(f"    N=100 [{sub_name}]: min_max_LHS = {val:+.7f}", flush=True)

print(f"\nTotal time: {time.time() - t_start:.1f}s")
