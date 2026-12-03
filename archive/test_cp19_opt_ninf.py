import numpy as np
from scipy import sparse
from scipy.optimize import linprog
import clarabel
from cp19_cert_engine import h, c42, svec_map

# Fast 25-node Clarabel (takes 0.15s per solve!) to scan optimal (lam, th, t0, delta) for N->inf!
g_fast = np.unique(np.concatenate([
    [0.0, 0.005, 0.02, 0.06, 0.10, 0.14, 0.19, 0.24, 0.28],
    np.linspace(0.30, 0.40, 11),
    [0.45, 0.52, 0.65, 0.80, 0.92, 0.98, 1.0]
]))

def fast_cert(lam, th, t0, p_lim, mode, L_fl_fixed=None, delta_cap=None, Hc=None):
    g = g_fast; n = len(g); idx, m = svec_map(n); s2 = np.sqrt(2.0)
    hx = h(g); psi = np.maximum(0.0, g - t0) * hx
    X = g[:,None]; Y = g[None,:]; ux = X+Y-X*Y; mx = np.maximum(X,Y)
    R0 = h(ux); Rth = h(th*mx + (1-th)*ux)
    use_v = (delta_cap is not None) or (mode == "chi")
    off_P = 0; off_S = m; off_phi = 2*m; off_w = off_phi+n; off_v = off_w+n
    off_z = off_v + (n if use_v else 0); nvar = off_z + 1
    q = np.zeros(nvar); q[off_z] = 1.0 if mode == "Lfl" else -1.0
    rows=[]; cols=[]; vals=[]; b_list=[]; r=0; cones=[]
    for j in range(n):
        for i in range(j+1):
            sc = 1.0 if i==j else 1.0/s2
            rows.append(r); cols.append(off_P+idx[(i,j)]); vals.append(sc)
            if i==j: rows.append(r); cols.append(off_phi+i); vals.append(2.0)
            else:
                rows.append(r); cols.append(off_phi+i); vals.append(1.0)
                rows.append(r); cols.append(off_phi+j); vals.append(1.0)
            b_list.append(float(Rth[i,j])); r += 1
    cones.append(clarabel.NonnegativeConeT(m))
    for j in range(n):
        for i in range(j+1):
            sc = 1.0 if i==j else 1.0/s2
            rows.append(r); cols.append(off_P+idx[(i,j)]); vals.append(-(1-lam)*sc)
            rows.append(r); cols.append(off_S+idx[(i,j)]); vals.append(sc)
            if i==j:
                rows.append(r); cols.append(off_phi+i); vals.append(-2*(1-lam))
                rows.append(r); cols.append(off_w+i); vals.append(2*(p_lim-g[i]))
                if delta_cap is not None: rows.append(r); cols.append(off_v+i); vals.append(2*(delta_cap-hx[i]))
                elif mode == "chi": rows.append(r); cols.append(off_v+i); vals.append(2*(hx[i]-Hc))
            else:
                rows.append(r); cols.append(off_phi+i); vals.append(-(1-lam))
                rows.append(r); cols.append(off_phi+j); vals.append(-(1-lam))
                rows.append(r); cols.append(off_w+j); vals.append(p_lim-g[i])
                rows.append(r); cols.append(off_w+i); vals.append(p_lim-g[j])
                if delta_cap is not None:
                    rows.append(r); cols.append(off_v+j); vals.append(delta_cap-hx[i])
                    rows.append(r); cols.append(off_v+i); vals.append(delta_cap-hx[j])
                elif mode == "chi":
                    rows.append(r); cols.append(off_v+j); vals.append(hx[i]-Hc)
                    rows.append(r); cols.append(off_v+i); vals.append(hx[j]-Hc)
            havg = 0.5*(hx[i]+hx[j]); base_c = float(lam*R0[i,j] - havg)
            if mode == "Lfl":
                if havg > 0: rows.append(r); cols.append(off_z); vals.append(-havg)
                b_list.append(base_c)
            elif mode == "cs":
                pavg = 0.5*(psi[i]+psi[j])
                if pavg > 0: rows.append(r); cols.append(off_z); vals.append(pavg)
                b_list.append(float(base_c + L_fl_fixed*havg))
            elif mode == "gt":
                if havg > 0: rows.append(r); cols.append(off_z); vals.append(havg)
                b_list.append(base_c)
            elif mode == "chi":
                zc = float(havg - Hc)
                if abs(zc) > 1e-16: rows.append(r); cols.append(off_z); vals.append(zc)
                b_list.append(float(base_c + L_fl_fixed*havg))
            r += 1
    cones.append(clarabel.NonnegativeConeT(m))
    for col in range(off_w, off_z):
        rows.append(r); cols.append(col); vals.append(-1.0); b_list.append(0.0); r += 1
    cones.append(clarabel.NonnegativeConeT(off_z - off_w))
    for k_ in range(m): rows.append(r); cols.append(off_P+k_); vals.append(-1.0); b_list.append(0.0); r += 1
    cones.append(clarabel.PSDTriangleConeT(n))
    for k_ in range(m): rows.append(r); cols.append(off_S+k_); vals.append(-1.0); b_list.append(0.0); r += 1
    cones.append(clarabel.PSDTriangleConeT(n))
    st = clarabel.DefaultSettings(); st.verbose = False
    sol = clarabel.DefaultSolver(sparse.csc_matrix((nvar,nvar)), q,
                                 sparse.csc_matrix((vals,(rows,cols)), shape=(r,nvar)),
                                 np.array(b_list), cones, st).solve()
    return float(sol.x[off_z])

def solve_lp_sparse(A_cfgs, B_cfgs, delta, p_lim, N=300):
    """Ultra-fast sparse HiGHS LP for exact finite N!"""
    H_max = float(h(p_lim))
    nA = len(A_cfgs); nB = len(B_cfgs)
    idx_B = N + (nA + nB) * N; idx_t = idx_B + 1; nvar = idx_t + 1
    c = np.zeros(nvar); c[idx_t] = 1.0
    rows=[]; cols=[]; vals=[]; b_ub=[]; r=0

    # Monotonicity
    for k in range(N - 1):
        rows.extend([r, r]); cols.extend([k, k+1]); vals.extend([-1.0, 1.0]); b_ub.append(0.0); r += 1
    # h_bar >= delta
    for k in range(N): rows.append(r); cols.append(k); vals.append(-1.0/N)
    b_ub.append(-delta); r += 1

    # Bernoulli-NWF (use 35 well-spaced m and 35 well-spaced k for speed — lower bound!)
    ms = np.unique(np.round(np.linspace(1, N - 1, min(N - 1, 50))).astype(int))
    ks = np.unique(np.round(np.linspace(1, N - 1, min(N - 1, 45))).astype(int))
    for m_ in ms:
        y = m_ / float(N)
        for k_ in ks:
            x = k_ / float(N)
            coeff = 1.0 - (1.0 - x) ** (1.0 / y)
            for j in range(m_):
                rows.append(r); cols.append(j); vals.append((coeff - 1.0) / N)
            for j in range(m_, N):
                rows.append(r); cols.append(j); vals.append(-1.0 / N)
            b_ub.append(-(1.0 - x) * delta); r += 1

    for ia, (Lfl, cs, gt, t0) in enumerate(A_cfgs):
        off = N + ia * N; d_t = c42 - t0
        for k in range(N):
            for j in range(k, N):
                rows.append(r); cols.append(j); vals.append(d_t / (N - k))
            rows.extend([r, r]); cols.extend([off + k, idx_B]); vals.extend([-1.0, -(1.0 - c42) * N / (N - k)])
            b_ub.append(0.0); r += 1
        for k in range(N):
            rows.append(r); cols.append(k); vals.append(-Lfl / N)
            rows.append(r); cols.append(off + k); vals.append(cs / N)
        rows.extend([r, r]); cols.extend([idx_B, idx_t]); vals.extend([gt, -1.0])
        b_ub.append(0.0); r += 1

    for ib, (Lfl, chi, gt, Hc) in enumerate(B_cfgs):
        off = N + nA * N + ib * N
        for k in range(N):
            rows.extend([r, r]); cols.extend([k, off + k]); vals.extend([1.0, -1.0])
            b_ub.append(Hc); r += 1
        for k in range(N):
            rows.append(r); cols.append(k); vals.append(-Lfl / N)
            rows.append(r); cols.append(off + k); vals.append(chi / N)
        rows.extend([r, r]); cols.extend([idx_B, idx_t]); vals.extend([gt, -1.0])
        b_ub.append(0.0); r += 1

    A_sp = sparse.csc_matrix((vals, (rows, cols)), shape=(r, nvar))
    bounds = [(0.0, H_max)] * N + [(0.0, None)] * ((nA + nB) * N + 1) + [(None, None)]
    res = linprog(c, A_ub=A_sp, b_ub=np.array(b_ub), bounds=bounds, method='highs')
    return float(res.fun) if res.success else -1e9

p_test = 0.383190
print(f"=== SCANNING OPTIMAL (lam, th, t0, delta) FOR N->inf AT p = {p_test:.6f} ===", flush=True)

for lam, th in [(0.830, 0.150), (0.834, 0.160), (0.836, 0.160), (0.838, 0.170), (0.842, 0.180), (0.846, 0.190), (0.850, 0.200)]:
    Lfl = fast_cert(lam, th, 0.332, p_test, "Lfl") + 2e-6
    best_t0 = None; best_score = -1.0
    for t0 in [0.320, 0.326, 0.332, 0.338, 0.344]:
        cs = fast_cert(lam, th, t0, p_test, "cs", L_fl_fixed=Lfl)
        sc = cs * (c42 - t0) / Lfl
        if sc > best_score: best_score = sc; best_t0 = (t0, cs)
    t0_opt, cs_opt = best_t0
    chi84 = fast_cert(lam, th, t0_opt, p_test, "chi", L_fl_fixed=Lfl, Hc=0.84)
    chi88 = fast_cert(lam, th, t0_opt, p_test, "chi", L_fl_fixed=Lfl, Hc=0.88)
    best_d = None
    for d in [0.24, 0.26, 0.28, 0.30, 0.32]:
        gt = fast_cert(lam, th, t0_opt, p_test, "gt", delta_cap=d)
        v200 = solve_lp_sparse([(Lfl, cs_opt, gt, t0_opt)], [(Lfl, chi84, gt, 0.84), (Lfl, chi88, gt, 0.88)], d, p_test, N=200)
        v400 = solve_lp_sparse([(Lfl, cs_opt, gt, t0_opt)], [(Lfl, chi84, gt, 0.84), (Lfl, chi88, gt, 0.88)], d, p_test, N=400)
        vinf = 2*v400 - v200
        if best_d is None or vinf > best_d[0]:
            best_d = (vinf, d, v200, v400, gt)
    print(f"  ({lam:.3f},{th:.3f}) t0={t0_opt:.3f}: Lfl={Lfl:.6f}, score={best_score:.4f}, chi84={chi84:.4f} | best d={best_d[1]:.2f} (gt={best_d[4]:.4f}): N400={best_d[3]:+.7f}, N->inf~{best_d[0]:+.7f}", flush=True)
