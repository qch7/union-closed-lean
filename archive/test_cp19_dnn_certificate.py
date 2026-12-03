import numpy as np
from scipy.optimize import minimize

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

c42 = 0.3828852599668
th_star = 0.10604564474

# ==============================================================================
# STEP 2A: EXACT DOUBLY-NONNEGATIVE (DNN) CERTIFICATE G = P + Q (P >= 0, Q >= 0 PSD)
#   For ANY completely positive J = sum_g a_g nu_g x nu_g:
#     E_J[ G ] = E_J[ P ] + E_J[ Q ] >= 0  AUTOMATICALLY!!
#   We want to certify c as large as possible in:
#     G(x, y) := K_2(x, y) + lam * (h(r_th(x, y)) - Havg) + alpha * D42(x, y) + (1 - 2c) * Havg
#              = P(x, y) + Q(x, y)   with P >= 0 entrywise, Q >= 0 PSD!!
#   Wait: check the sign!
#     We know:
#       (1) 2(1-p) H + E_J[K_2] <= H   (from E_{J_0}[h(s)] <= H and J >= J_0, K_2 <= 0)
#           ==> E_J[K_2] <= (2p - 1) H
#       (2) E_J[h(r_th) - Havg] <= 0
#       (3) E_mu[(c42 - X) h(X)] <= 0  ==> E_J[D42] <= 0 where D42(x,y) = 0.5*((c42-x)h(x) + (c42-y)h(y))
#     Multiply (2) by lam >= 0 and (3) by alpha >= 0 and add to (1):
#       E_J[ K_2 + lam*(h(r_th) - Havg) + alpha*D42 ] <= (2p - 1) H
#     Now if G(x, y) := K_2 + lam*(h(r_th) - Havg) + alpha*D42 + (1 - 2c)*Havg = P + Q
#     (with P >= 0 entrywise and Q PSD), then E_J[G] >= 0, so:
#       (2p - 1) H + (1 - 2c) H >= 0  ==>  p >= c !!
#   Note: ZERO S_var needed! ONLY K_2 <= 0 + J >= J_0 + J completely positive + G2!
# ==============================================================================

def build_matrices(M, th):
    # Grid on [0, 1] including 0 and 1 (or fine interior + 0, 1)
    xs = np.linspace(0.0, 1.0, M)
    X, Y = np.meshgrid(xs, xs, indexing='ij')
    S = X + Y - X * Y
    R = th * np.maximum(X, Y) + (1.0 - th) * S
    hX = h(X); hY = h(Y)
    Havg = 0.5 * (hX + hY)
    K2 = h(S) - (1.0 - Y) * hX - (1.0 - X) * hY
    Mth = h(R) - Havg
    D42 = 0.5 * ((c42 - X) * hX + (c42 - Y) * hY)
    return xs, K2, Mth, D42, Havg

def check_dnn_dykstra(G, iters=600, tol=1e-10):
    """Project G onto DNN = {P + Q : P >= 0 entrywise, Q >= 0 PSD}?
    Wait: G in Cone(P >= 0) + Cone(Q PSD)  <==>  dist(G, R_+^{MxM} + S_+^M) = 0!
    By Moreau / Alternating projections on (P, Q) with P + Q = G:
      Equivalently, we want Q PSD such that G - Q >= 0 (i.e. Q <= G entrywise)!
      So we alternate:
        1) Q <- min(Q, G)  (entrywise projection onto {Q <= G})
        2) Q <- PSD_proj(Q) (spectral projection onto S_+^M)
      With Dykstra's algorithm (exact projection onto intersection of two closed convex sets)!
    Returns: min(G - Q_psd), max_violation, Q_psd
    """
    Q = 0.5 * (G + G.T)
    p_inc = np.zeros_like(Q)
    q_inc = np.zeros_like(Q)
    for it in range(iters):
        # Project onto {Q <= G}
        Y = Q + p_inc
        Q1 = np.minimum(Y, G)
        p_inc = Y - Q1
        # Project onto S_+^M
        Z = Q1 + q_inc
        Z = 0.5 * (Z + Z.T)
        w, v = np.linalg.eigh(Z)
        Q = (v * np.maximum(w, 0.0)) @ v.T
        Q = 0.5 * (Q + Q.T)
        q_inc = Z - Q
        if it % 50 == 49:
            viol = float(np.max(np.maximum(0.0, Q - G)))
            if viol < tol:
                break
    # Final exact PSD Q:
    w, v = np.linalg.eigh(0.5 * (Q + Q.T))
    Q_psd = (v * np.maximum(w, 0.0)) @ v.T
    P_rem = G - Q_psd
    min_P = float(np.min(P_rem))
    # Count significant eigenvalues of Q_psd
    pos_eigs = w[w > 1e-6]
    return min_P, pos_eigs, Q_psd

print("=== STEP 2A: EXACT DOUBLY-NONNEGATIVE (G = P + Q) CERTIFICATE FOR G1(th) + G2 ===")
M = 61
for th, lam_init, alp_init, c_test_list in [
    (th_star, 0.35, 0.25, [0.3832, 0.3835, 0.3840]),
    (0.50,    0.85, 0.65, [0.3840, 0.3860, 0.3875, 0.3880]),
]:
    xs, K2, Mth, D42, Havg = build_matrices(M, th)
    print(f"\n--- theta = {th:.5f} (M={M} grid) ---")
    # Search (lam, alpha) via Powell to maximize min_P at a given c, or binary search c!
    for c_tgt in c_test_list:
        def obj(par):
            lam = max(0.0, par[0])
            alp = max(0.0, par[1])
            G = K2 + lam * Mth + alp * D42 + (1.0 - 2.0 * c_tgt) * Havg
            min_P, _, _ = check_dnn_dykstra(G, iters=120, tol=1e-8)
            return -min_P
        # Coarse grid first to find good (lam, alp)
        best_v = -1e9; best_pa = (lam_init, alp_init)
        for lam in np.linspace(0.05, 1.5, 8):
            for alp in np.linspace(0.0, 1.5, 8):
                G = K2 + lam * Mth + alp * D42 + (1.0 - 2.0 * c_tgt) * Havg
                mp, _, _ = check_dnn_dykstra(G, iters=60, tol=1e-7)
                if mp > best_v:
                    best_v = mp; best_pa = (lam, alp)
        # Refine with Nelder-Mead
        res = minimize(obj, list(best_pa), method='Nelder-Mead', options={'maxiter': 40, 'xatol': 1e-3, 'fatol': 1e-6})
        lam_o, alp_o = max(0.0, res.x[0]), max(0.0, res.x[1])
        G = K2 + lam_o * Mth + alp_o * D42 + (1.0 - 2.0 * c_tgt) * Havg
        min_P, eigs, Q_psd = check_dnn_dykstra(G, iters=400, tol=1e-10)
        status = "CERTIFIED!!" if min_P >= -1e-7 else "FAIL"
        top_eigs = np.sort(eigs)[::-1][:5]
        print(f"  c={c_tgt:.4f}: {status:11s} | min(P)={min_P:+.2e} | lam={lam_o:.4f}, alp={alp_o:.4f} | rank(Q)={len(eigs):2d}, top_eigs={np.round(top_eigs, 4)}")
