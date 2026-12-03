import os as _os
import time
import numpy as np
from scipy import sparse
import clarabel
from cp19_cert_engine import h, c42, build_master_grid, eval_leftsqrt_basis, eval_G_on_pts, svec_map, unpack_sym, solve_lp_exact_N

def solve_exact_boundary_cert(lam, th, t0, p_lim, g, mode="Lfl", L_fl_fixed=None, delta_cap=None, Hc=None,
                              eps_g1=8e-7, eps_g2=8e-7, n_rounds=6):
    """
    For Lfl, cs, gt: enforce EXACT boundary zeros:
      P[0,:]=P[-1,:]=0, S[0,:]=S[-1,:]=0, phi[0]=phi[-1]=0, w[0]=w[-1]=0, (and v[0]=v[-1]=0 for gt)!
    (Wait: check if gt needs S[-1,-1] or v[0] nonzero — test both, here drop0+dropLast!)
    For chi: enforce P[0,:]=0, phi[0]=0, and add +5e-6 constant pad on G2 near y=1 (or everywhere: eps_g2*(havg + 0.01))
      so G2 is strictly positive at (1, 1) too!
    """
    K = len(g)
    zero_both = (mode in ("Lfl", "cs", "gt"))
    if zero_both:
        # Active indices for P, S, phi, w, v are 1 .. K-2 (count = K - 2)
        act_P = list(range(1, K - 1))
        act_S = list(range(1, K - 1))
        act_phi = list(range(1, K - 1))
        act_w = list(range(1, K - 1))
        act_v = list(range(1, K - 1))
    else:
        # chi: P on 1..K-1, phi on 1..K-1, S, w, v on 0..K-1
        act_P = list(range(1, K))
        act_S = list(range(0, K))
        act_phi = list(range(1, K))
        act_w = list(range(0, K))
        act_v = list(range(0, K))

    map_P = {gi: i for i, gi in enumerate(act_P)}
    map_S = {gi: i for i, gi in enumerate(act_S)}
    map_phi = {gi: i for i, gi in enumerate(act_phi)}
    map_w = {gi: i for i, gi in enumerate(act_w)}
    map_v = {gi: i for i, gi in enumerate(act_v)}

    nP, nS = len(act_P), len(act_S)
    idxP, mP = svec_map(nP)
    idxS, mS = svec_map(nS)
    s2 = np.sqrt(2.0)

    use_v = (delta_cap is not None) or (mode == "chi")
    off_P = 0
    off_S = mP
    off_phi = mP + mS
    off_w = off_phi + len(act_phi)
    off_v = off_w + len(act_w)
    off_z = off_v + (len(act_v) if use_v else 0)
    nvar = off_z + 1

    q = np.zeros(nvar)
    q[off_z] = 1.0 if mode == "Lfl" else -1.0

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

    def add_quad(rows, cols, vals, r_idx, off_M, idxM, mp, ex_i, ex_w, ey_i, ey_w, mult):
        acc = {}
        for ia, wa in zip(ex_i, ex_w):
            if ia not in mp or wa == 0.0: continue
            a = mp[ia]
            for ib, wb in zip(ey_i, ey_w):
                if ib not in mp or wb == 0.0: continue
                b = mp[ib]
                u, v_ = (a, b) if a <= b else (b, a)
                k = idxM[(u, v_)]
                sc = 1.0 if u == v_ else (1.0 / s2)
                acc[k] = acc.get(k, 0.0) + mult * wa * wb * sc
        for k, val in acc.items():
            if abs(val) > 1e-16:
                rows.append(r_idx); cols.append(off_M + k); vals.append(val)

    def add_lin(rows, cols, vals, r_idx, off_vec, mp, ex_i, ex_w, ey_i, ey_w, mx, my):
        acc = {}
        for ia, wa in zip(ex_i, ex_w):
            if ia in mp and wa != 0.0 and mx != 0.0:
                a = mp[ia]; acc[a] = acc.get(a, 0.0) + mx * wa
        for ib, wb in zip(ey_i, ey_w):
            if ib in mp and wb != 0.0 and my != 0.0:
                b = mp[ib]; acc[b] = acc.get(b, 0.0) + my * wb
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
            add_quad(rows, cols, vals, row_idx, off_P, idxP, map_P, ex_i, (float(px0[r]), float(px1[r])),
                     ey_i, (float(py0[r]), float(py1[r])), 1.0)
            add_lin(rows, cols, vals, row_idx, off_phi, map_phi, ex_i, (float(lx0[r]), float(lx1[r])),
                    ey_i, (float(ly0[r]), float(ly1[r])), 1.0, 1.0)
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
            add_quad(rows, cols, vals, row_idx, off_P, idxP, map_P, ex_i, ex_p, ey_i, ey_p, -(1.0 - lam))
            add_lin(rows, cols, vals, row_idx, off_phi, map_phi, ex_i, ex_l, ey_i, ey_l, -(1.0 - lam), -(1.0 - lam))
            add_quad(rows, cols, vals, row_idx, off_S, idxS, map_S, ex_i, ex_p, ey_i, ey_p, 1.0)
            add_lin(rows, cols, vals, row_idx, off_w, map_w, ex_i, ex_l, ey_i, ey_l,
                    float(p_lim - y2[r]), float(p_lim - x2[r]))
            if delta_cap is not None:
                add_lin(rows, cols, vals, row_idx, off_v, map_v, ex_i, ex_l, ey_i, ey_l,
                        float(delta_cap - hy2[r]), float(delta_cap - hx2[r]))
            elif mode == "chi":
                add_lin(rows, cols, vals, row_idx, off_v, map_v, ex_i, ex_l, ey_i, ey_l,
                        float(hy2[r] - Hc), float(hx2[r] - Hc))

            havg = 0.5 * (hx2[r] + hy2[r])
            extra_pad = 5e-6 if mode == "chi" else 0.0
            base_c = float(lam * R02[r] - havg - eps_g2 * havg - extra_pad)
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
        cones.append(clarabel.PSDTriangleConeT(nP))
        for k in range(mS):
            rows.append(row_idx); cols.append(off_S + k); vals.append(-1.0); b_list.append(0.0); row_idx += 1
        cones.append(clarabel.PSDTriangleConeT(nS))

        st = clarabel.DefaultSettings(); st.verbose = False
        st.tol_gap_abs = 1e-10; st.tol_gap_rel = 1e-10; st.tol_feas = 1e-10
        sol = clarabel.DefaultSolver(sparse.csc_matrix((nvar, nvar)), q,
                                     sparse.csc_matrix((vals, (rows, cols)), shape=(row_idx, nvar)),
                                     np.array(b_list), cones, st).solve()

        # Reconstruct full KxK matrices, adding +1e-10*I on active block so Cholesky PSD is 100% strictly certified!
        P_sub = unpack_sym(sol.x[off_P:off_P+mP], nP, idxP)
        evP, VP = np.linalg.eigh(P_sub)
        P_sub_psd = (VP * np.maximum(evP, 1e-10)) @ VP.T
        P_full = np.zeros((K, K))
        for a, ga in enumerate(act_P):
            for b, gb in enumerate(act_P):
                P_full[ga, gb] = P_sub_psd[a, b]

        S_sub = unpack_sym(sol.x[off_S:off_S+mS], nS, idxS)
        evS, VS = np.linalg.eigh(S_sub)
        S_sub_psd = (VS * np.maximum(evS, 1e-10)) @ VS.T
        S_full = np.zeros((K, K))
        for a, ga in enumerate(act_S):
            for b, gb in enumerate(act_S):
                S_full[ga, gb] = S_sub_psd[a, b]

        phi_full = np.zeros(K)
        for a, ga in enumerate(act_phi): phi_full[ga] = sol.x[off_phi + a]
        w_full = np.zeros(K)
        for a, ga in enumerate(act_w): w_full[ga] = max(float(sol.x[off_w + a]), 0.0)
        v_full = np.zeros(K)
        if use_v:
            for a, ga in enumerate(act_v): v_full[ga] = max(float(sol.x[off_v + a]), 0.0)
        z_val = float(sol.x[off_z])

        G1, G2 = eval_G_on_pts(lam, th, t0, p_lim, g, P_full, S_full, phi_full, w_full, v_full,
                               mode, z_val, scan_pts, L_fl_fixed, delta_cap, Hc)
        min1 = float(G1.min()); min2 = float(G2.min())

        if min1 >= -1e-11 and min2 >= -1e-11:
            break

        added = 0
        tri = np.triu_indices(len(scan_pts))
        if min1 < -1e-11:
            vals1 = G1[tri]; bad = np.where(vals1 < -1e-11)[0]
            for idx_b in bad[np.argsort(vals1[bad])[:120]]:
                x_, y_ = float(scan_pts[tri[0][idx_b]]), float(scan_pts[tri[1][idx_b]])
                if (x_ == 0.0 or x_ >= 1e-5) and (y_ == 0.0 or y_ >= 1e-5):
                    pair_list_1.append((x_, y_)); added += 1
        if min2 < -1e-11:
            vals2 = G2[tri]; bad = np.where(vals2 < -1e-11)[0]
            for idx_b in bad[np.argsort(vals2[bad])[:150]]:
                x_, y_ = float(scan_pts[tri[0][idx_b]]), float(scan_pts[tri[1][idx_b]])
                if (x_ == 0.0 or x_ >= 1e-5) and (y_ == 0.0 or y_ >= 1e-5):
                    pair_list_2.append((x_, y_)); added += 1
        if added == 0:
            break

    return dict(z=z_val, status=str(sol.status), min1=min1, min2=min2, rnd=rnd,
                P=P_full, S=S_full, phi=phi_full, w=w_full, v=v_full)

t_all = time.time()
lam, th, t0 = 0.836, 0.160, 0.332
g = build_master_grid(t0=t0)
delta = 0.30
p_test = 0.383180

print(f"=== GENERATING 4 EXACT-BOUNDARY CERTIFICATES AT p = {p_test:.6f} ===", flush=True)
c_Lfl = solve_exact_boundary_cert(lam, th, t0, p_test, g, mode="Lfl")
print(f"  [1] Lfl:      {c_Lfl['z']:.8f} ({c_Lfl['status'][:3]}, r={c_Lfl['rnd']}) | minG1={c_Lfl['min1']:+.2e}, minG2={c_Lfl['min2']:+.2e}", flush=True)

Lfl_cert = round(c_Lfl['z'] + 5e-7, 8)
c_cs = solve_exact_boundary_cert(lam, th, t0, p_test, g, mode="cs", L_fl_fixed=Lfl_cert)
print(f"  [2] cs:       {c_cs['z']:.7f} ({c_cs['status'][:3]}, r={c_cs['rnd']}) | minG1={c_cs['min1']:+.2e}, minG2={c_cs['min2']:+.2e}", flush=True)

c_gt = solve_exact_boundary_cert(lam, th, t0, p_test, g, mode="gt", delta_cap=delta)
print(f"  [3] gt(.30):  {c_gt['z']:.7f} ({c_gt['status'][:3]}, r={c_gt['rnd']}) | minG1={c_gt['min1']:+.2e}, minG2={c_gt['min2']:+.2e}", flush=True)

c_chi = solve_exact_boundary_cert(lam, th, t0, p_test, g, mode="chi", L_fl_fixed=Lfl_cert, Hc=0.84)
print(f"  [4] chi(.84): {c_chi['z']:.7f} ({c_chi['status'][:3]}, r={c_chi['rnd']}) | minG1={c_chi['min1']:+.2e}, minG2={c_chi['min2']:+.2e}", flush=True)

# Certified constants (strictly rounded conservatively!)
cs_cert = round(c_cs['z'] - 1e-6, 7)
gt_cert = round(c_gt['z'] - 1e-6, 7)
chi_cert = round(c_chi['z'] - 1e-6, 7)

np.savez(
    _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "cp19_clean_certs_0383180.npz"),
    p_lim=p_test, lam=lam, th=th, t0=t0, delta=delta, Hc=0.84, g=g,
    Lfl_cert=Lfl_cert, cs_cert=cs_cert, gt_cert=gt_cert, chi_cert=chi_cert,
    Lfl_P=c_Lfl['P'], Lfl_S=c_Lfl['S'], Lfl_phi=c_Lfl['phi'], Lfl_w=c_Lfl['w'],
    cs_P=c_cs['P'], cs_S=c_cs['S'], cs_phi=c_cs['phi'], cs_w=c_cs['w'],
    gt_P=c_gt['P'], gt_S=c_gt['S'], gt_phi=c_gt['phi'], gt_w=c_gt['w'], gt_v=c_gt['v'],
    chi_P=c_chi['P'], chi_S=c_chi['S'], chi_phi=c_chi['phi'], chi_w=c_chi['w'], chi_v=c_chi['v'],
)

A_cfgs = [(Lfl_cert, cs_cert, gt_cert, t0)]
B_cfgs = [(Lfl_cert, chi_cert, gt_cert, 0.84)]
print(f"\nCertified constants: Lfl={Lfl_cert:.8f}, cs={cs_cert:.7f}, gt={gt_cert:.7f}, chi84={chi_cert:.7f}")
for N in [1, 2, 5, 10, 50, 100, 200, 400]:
    v, d = solve_lp_exact_N(A_cfgs, B_cfgs, [], delta, p_test, N)
    print(f"  N={N:3d}: min_max_LHS = {v:+.7f} | duals(A, B84) = {np.round(d, 4)}", flush=True)
print(f"Done in {time.time() - t_all:.1f}s!")
