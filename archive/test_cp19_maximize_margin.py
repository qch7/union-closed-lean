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
th42 = 0.10604564474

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

def clarabel_certify_v2(lam, th, t0, p_lim, g, mode="Lfl", L_fl_fixed=None, delta_cap=None, Hc=None):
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
    off_P = 0
    off_S = m if use_P else 0
    off_phi = off_S + m
    off_w = off_phi + (n if use_P else 0)
    off_v = off_w + n
    off_z = off_v + (n if use_v else 0)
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

    n_nn = n + (n if use_v else 0)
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
    settings.tol_gap_abs = 1e-9
    settings.tol_gap_rel = 1e-9
    settings.tol_feas = 1e-9
    solver = clarabel.DefaultSolver(P_quad, q, A, b, cones, settings)
    sol = solver.solve()
    return float(sol.x[off_z]), str(sol.status)

def solve_system_bernoulli(A_cfgs, B_cfgs, C_cfgs, delta, p_lim, M=100):
    H_max = float(h(p_lim))
    nA = len(A_cfgs); nB = len(B_cfgs)
    nvar = M + nA * M + nB * M + 2
    idx_B = M + nA * M + nB * M; idx_t = idx_B + 1
    c = np.zeros(nvar); c[idx_t] = 1.0
    A_ub = []; b_ub = []

    for k in range(M - 1):
        row = np.zeros(nvar); row[k] = -1.0; row[k+1] = 1.0
        A_ub.append(row); b_ub.append(0.0)
    row = np.zeros(nvar); row[:M] = -1.0 / M
    A_ub.append(row); b_ub.append(-delta)

    # Dense Bernoulli-NWF constraints!
    ks_grid = np.unique(np.concatenate([
        np.round(np.linspace(1, M - 1, 25)).astype(int),
        [M - 5, M - 4, M - 3, M - 2, M - 1]
    ]))
    ks_grid = ks_grid[(ks_grid >= 1) & (ks_grid < M)]
    for m in range(1, M):
        y = m / float(M)
        for k in ks_grid:
            x = k / float(M)
            coeff = 1.0 - (1.0 - x) ** (1.0 / y)
            row = np.zeros(nvar); row[:M] = -1.0 / M; row[:m] += coeff / M
            A_ub.append(row); b_ub.append(-(1.0 - x) * delta)

    for ia, (Lfl, cs, gt, t0) in enumerate(A_cfgs):
        off = M + ia * M; d_t = c42 - t0
        for k in range(M):
            row = np.zeros(nvar); row[k:M] = d_t / (M - k); row[off + k] = -1.0; row[idx_B] = -(1.0 - c42) * M / (M - k)
            A_ub.append(row); b_ub.append(0.0)
        row = np.zeros(nvar); row[:M] = -Lfl / M; row[off:off+M] = cs / M; row[idx_B] = gt; row[idx_t] = -1.0
        A_ub.append(row); b_ub.append(0.0)

    for ib, (Lfl, chi, gt, Hc) in enumerate(B_cfgs):
        off = M + nA * M + ib * M
        for k in range(M):
            row = np.zeros(nvar); row[k] = 1.0; row[off + k] = -1.0
            A_ub.append(row); b_ub.append(Hc)
        row = np.zeros(nvar); row[:M] = -Lfl / M; row[off:off+M] = chi / M; row[idx_B] = gt; row[idx_t] = -1.0
        A_ub.append(row); b_ub.append(0.0)

    for (Lfl, gt) in C_cfgs:
        row = np.zeros(nvar); row[:M] = -Lfl / M; row[idx_B] = gt; row[idx_t] = -1.0
        A_ub.append(row); b_ub.append(0.0)

    bounds = [(0.0, H_max)] * M + [(0.0, None)] * (nA * M + nB * M + 1) + [(None, None)]
    res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=bounds, method='highs')
    if not res.success: return 1e9, None, None
    h_opt = res.x[:M]; B_opt = res.x[idx_B]
    # Dual multipliers on the last (nA + nB + len(C)) rows!
    duals = -res.ineqlin.marginals[-(nA + nB + len(C_cfgs)):]
    return float(res.fun), (round(float(h_opt[0]),4), round(float(np.mean(h_opt)),4), round(float(h_opt[-1]),4), round(float(B_opt),5)), duals

g = build_dense_grid()
p_test = 0.38320
print(f"=== FAST CACHED MARGIN + MINIMAL-INEQUALITY ANALYSIS AT p = {p_test:.5f} (M=100) ===", flush=True)

# Cache Lfl and gt by (lam, th)!
pairs = [
    (0.836, 0.160),
    (0.840, 0.170),
    (0.860, 0.080),
    (0.860, th42),
    (0.875, 0.080),
]
Lfl_cache = {}
for lam, th in pairs:
    Lfl, _ = clarabel_certify_v2(lam, th, 0.33, p_test, g, mode="Lfl")
    Lfl_cache[(lam, th)] = Lfl + 1e-6

# Check tail ratios for (0.860, 0.080), (0.860, th42), (0.875, 0.080) at delta = 0.30, 0.32, 0.34
gt_cache = {}
for d in [0.28, 0.30, 0.32, 0.34, 0.36]:
    for lam, th in pairs:
        gt, _ = clarabel_certify_v2(lam, th, 0.33, p_test, g, mode="gt", delta_cap=d)
        gt_cache[(lam, th, d)] = gt
    print(f"  d={d:.2f} rho_tail: " + ", ".join(f"({l},{t:.3f}):{Lfl_cache[(l,t)]/gt_cache[(l,t,d)]:.4f}" for l, t in pairs[2:]), flush=True)

# Compute cs for (0.836, 0.160) and (0.840, 0.170) at several t0, and chi for (0.836, 0.160) at Hc = 0.80, 0.84, 0.88, 0.92!
A_list = []
for lam, th, t0 in [(0.836, 0.160, 0.332), (0.840, 0.170, 0.335), (0.840, 0.170, 0.340)]:
    Lfl = Lfl_cache[(lam, th)]
    cs, _ = clarabel_certify_v2(lam, th, t0, p_test, g, mode="cs", L_fl_fixed=Lfl)
    A_list.append((lam, th, t0, Lfl, cs))
    print(f"  A({lam},{th},t0={t0}): Lfl={Lfl:.6f}, cs={cs:.5f}, score={cs*(c42-t0)/Lfl:.4f}", flush=True)

B_list = []
for lam, th, Hc in [(0.836, 0.160, 0.80), (0.836, 0.160, 0.84), (0.836, 0.160, 0.88), (0.836, 0.160, 0.92)]:
    Lfl = Lfl_cache[(lam, th)]
    chi, _ = clarabel_certify_v2(lam, th, 0.33, p_test, g, mode="chi", L_fl_fixed=Lfl, Hc=Hc)
    B_list.append((lam, th, Hc, Lfl, chi))
    print(f"  B({lam},{th},Hc={Hc}): Lfl={Lfl:.6f}, chi={chi:.5f}, chi/Lfl={chi/Lfl:.1f}", flush=True)

print("\n--- FULL SYSTEM AT p = 0.38320 ---", flush=True)
for d in [0.28, 0.30, 0.32, 0.34, 0.36]:
    A_cfgs = [(Lfl, cs, gt_cache[(lam, th, d)], t0) for lam, th, t0, Lfl, cs in A_list]
    B_cfgs = [(Lfl, chi, gt_cache[(lam, th, d)], Hc) for lam, th, Hc, Lfl, chi in B_list]
    C_cfgs = [(Lfl_cache[(lam, th)], gt_cache[(lam, th, d)]) for lam, th in pairs[2:]]
    t_val, info, duals = solve_system_bernoulli(A_cfgs, B_cfgs, C_cfgs, d, p_test, M=100)
    print(f"  d={d:.2f}: min_max_LHS = {t_val:+.6f} {info} | duals={np.round(duals, 3)}", flush=True)

# ALSO TEST ULTRA-MINIMAL 2-PAIR SYSTEM: ONLY (0.836, 0.160) [for A & B] + (0.860, 0.080) [for C]!!
print("\n--- ULTRA-MINIMAL 2-PAIR SYSTEM ((0.836,0.160) + (0.860,0.080)) AT p = 0.38320 ---", flush=True)
for d in [0.28, 0.30, 0.32, 0.34]:
    A_cfgs = [(A_list[0][3], A_list[0][4], gt_cache[(0.836, 0.160, d)], A_list[0][2])]
    B_cfgs = [(Lfl, chi, gt_cache[(lam, th, d)], Hc) for lam, th, Hc, Lfl, chi in B_list]
    C_cfgs = [(Lfl_cache[(0.860, 0.080)], gt_cache[(0.860, 0.080, d)])]
    t_val, info, duals = solve_system_bernoulli(A_cfgs, B_cfgs, C_cfgs, d, p_test, M=100)
    print(f"  d={d:.2f}: min_max_LHS = {t_val:+.6f} {info} | duals={np.round(duals, 3)}", flush=True)
