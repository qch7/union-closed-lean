import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
CERTS = _os.path.join(_os.path.dirname(_HERE), "certificates", "cp19_clean_certs_0383180.npz")
import math
import time
import numpy as np

# ==============================================================================
# 100% IEEE-754 OUTWARD-ROUNDED RIGOROUS INTERVAL ARITHMETIC VERIFIER (PART 1)
# Proves ALL 4 continuum [0, 1]^2 RLT-copositive certificates at p = 0.383180:
#   [1] L_fl  <= 0.00066166
#   [2] c_s   >= 0.0473455  (at t0 = 0.332, with L_fl = 0.00066166)
#   [3] g_t   >= 0.0152303  (for int h dmu <= delta = 0.30)
#   [4] chi84 >= 0.0180305  (for int h dmu >= Hc = 0.84, with L_fl = 0.00066166)
# ZERO sampling trust. ZERO eigh/cholesky trust. ZERO boundary gaps.
# ==============================================================================

LN2_LO = math.nextafter(math.log(2.0), -math.inf)
LN2_HI = math.nextafter(math.log(2.0), math.inf)

def rd_lo(x, ulps=4):
    y = np.asarray(x, dtype=np.float64)
    for _ in range(ulps): y = np.nextafter(y, -np.inf)
    return y

def rd_hi(x, ulps=4):
    y = np.asarray(x, dtype=np.float64)
    for _ in range(ulps): y = np.nextafter(y, np.inf)
    return y

def s_lo(x, ulps=4):
    y = float(x)
    for _ in range(ulps): y = math.nextafter(y, -math.inf)
    return y

def s_hi(x, ulps=4):
    y = float(x)
    for _ in range(ulps): y = math.nextafter(y, math.inf)
    return y

def iv_add(a0, a1, b0, b1):
    return rd_lo(a0 + b0), rd_hi(a1 + b1)

def iv_sub(a0, a1, b0, b1):
    return rd_lo(a0 - b1), rd_hi(a1 - b0)

def iv_mul(a0, a1, b0, b1):
    p1 = a0 * b0; p2 = a0 * b1; p3 = a1 * b0; p4 = a1 * b1
    return rd_lo(np.minimum(np.minimum(p1, p2), np.minimum(p3, p4))), rd_hi(np.maximum(np.maximum(p1, p2), np.maximum(p3, p4)))

def iv_scale(c, a0, a1):
    if c >= 0.0: return rd_lo(c * a0), rd_hi(c * a1)
    return rd_lo(c * a1), rd_hi(c * a0)

def h_pt_iv(t):
    t = np.asarray(t, dtype=np.float64)
    tc = np.clip(t, 1e-300, 1.0 - 1e-16)
    v = np.where((t <= 0.0) | (t >= 1.0), 0.0, -(tc * np.log2(tc) + (1.0 - tc) * np.log2(1.0 - tc)))
    lo = np.where((t <= 0.0) | (t >= 1.0), 0.0, rd_lo(v, 16))
    hi = np.where((t <= 0.0) | (t >= 1.0), 0.0, rd_hi(v, 16))
    return lo, hi

def iv_h(z0, z1):
    ha0, ha1 = h_pt_iv(z0); hb0, hb1 = h_pt_iv(z1)
    lo = np.minimum(ha0, hb0)
    hi = np.where((z0 <= 0.5) & (0.5 <= z1), 1.0, np.maximum(ha1, hb1))
    return lo, hi

def iv_hprime(z0, z1):
    return rd_lo(np.log2((1.0 - z1) / z1), 16), rd_hi(np.log2((1.0 - z0) / z0), 16)

def iv_quad_min_on_unit(A0, B0, C0):
    f0 = A0
    f1 = rd_lo(rd_lo(A0 + B0) + C0)
    res = np.minimum(f0, f1)
    has_int = (C0 > 0.0) & (B0 < 0.0) & (-B0 < 2.0 * C0)
    if np.any(has_int):
        Cs = np.where(has_int, C0, 1.0); Bs = np.where(has_int, B0, 0.0)
        f_int = rd_lo(A0 - rd_hi(rd_hi(Bs * Bs) / rd_lo(4.0 * Cs)))
        res = np.where(has_int, np.minimum(res, f_int), res)
    return res

def certify_psd_gershgorin(M, name, active_idx):
    K = M.shape[0]
    mask = np.zeros(K, dtype=bool); mask[active_idx] = True
    assert np.array_equal(M, M.T), f"{name}: not symmetric!"
    for i in range(K):
        for j in range(K):
            if not (mask[i] and mask[j]):
                assert M[i, j] == 0.0, f"{name}: nonzero outside active block at ({i},{j})!"
    A = M[np.ix_(active_idx, active_idx)].copy()
    d = A.shape[0]; alpha = 5e-11
    L = np.linalg.cholesky(A - alpha * np.eye(d))
    R_abs_hi = np.zeros((d, d), dtype=np.float64)
    for i in range(d):
        for j in range(d):
            s0 = 0.0; s1 = 0.0
            for k in range(min(i, j) + 1):
                p = L[i, k] * L[j, k]
                s0 = s_lo(s0 + s_lo(p, 1), 1); s1 = s_hi(s1 + s_hi(p, 1), 1)
            target = A[i, j] - (alpha if i == j else 0.0)
            t0 = s_lo(target, 1) if i == j else target
            t1 = s_hi(target, 1) if i == j else target
            R_abs_hi[i, j] = max(abs(s_lo(t0 - s1, 1)), abs(s_hi(t1 - s0, 1)))
    row_sum_hi = 0.0
    for i in range(d):
        rs = 0.0
        for j in range(d): rs = s_hi(rs + R_abs_hi[i, j], 1)
        if rs > row_sum_hi: row_sum_hi = rs
    assert row_sum_hi < alpha, f"{name}: Gershgorin FAILED: {row_sum_hi:.3e} >= {alpha:.3e}"
    return alpha - row_sum_hi

def verify_certificate(cert_name, mode, z_cert, Lfl_cert, delta, Hc, p_lim, lam, th, t0, g, P, S, phi, w, v):
    t_start = time.time()
    K = len(g)
    lin_lo, lin_hi = 0.46, 0.54
    hg_lo, hg_hi = h_pt_iv(g)
    g1 = float(g[1]); hg1_lo, hg1_hi = float(hg_lo[1]), float(hg_hi[1])
    gm2 = float(g[-2]); hgm2_lo, hgm2_hi = float(hg_lo[-2]), float(hg_hi[-2])

    assert np.all(w >= 0.0) and np.all(v >= 0.0)
    zero_both = (mode in ("Lfl", "cs", "gt"))
    act_P = list(range(1, K - 1)) if zero_both else list(range(1, K))
    act_S = list(range(1, K - 1)) if zero_both else list(range(0, K))
    if zero_both:
        assert phi[0] == 0.0 and phi[-1] == 0.0 and w[0] == 0.0 and w[-1] == 0.0 and v[0] == 0.0 and v[-1] == 0.0
    else:
        assert phi[0] == 0.0
    eigP_lo = certify_psd_gershgorin(P, f"{cert_name}.P", act_P)
    eigS_lo = certify_psd_gershgorin(S, f"{cert_name}.S", act_S)

    oml_lo, oml_hi = s_lo(1.0 - lam, 2), s_hi(1.0 - lam, 2)
    omt_lo, omt_hi = s_lo(1.0 - th, 2), s_hi(1.0 - th, 2)

    # REGION F: Left Corner [0, g1]^2 (0 <= x <= y <= g1)
    def gamma_bounds(gamma_lo, gamma_hi):
        ratio_hi = s_hi(g1 / hg1_lo, 4)
        beta_hi = s_hi(2.0 * math.sqrt(gamma_hi) * ratio_hi, 8)
        sub_hi = s_hi((g1 * g1) / s_lo(s_lo(1.0 - 2.0 * g1, 4) * hg1_lo * LN2_LO, 4), 8)
        alpha_lo = s_lo(gamma_lo * s_lo(1.0 - g1 - sub_hi, 4), 4)
        return beta_hi, alpha_lo

    beta_th_hi, alpha_th_lo = gamma_bounds(omt_lo, omt_hi)
    beta_0_hi, alpha_0_lo = gamma_bounds(1.0, 1.0)

    phi1_over_lo = s_lo(phi[1] / (hg1_hi if phi[1] >= 0 else hg1_lo), 4)
    phi1_over_hi = s_hi(phi[1] / (hg1_lo if phi[1] >= 0 else hg1_hi), 4)
    P11_over_hi = s_hi(P[1, 1] / hg1_lo, 4)
    P11_over_lo = s_lo(P[1, 1] / hg1_hi, 4)
    A1_lo = s_lo(1.0 - phi1_over_hi, 4)
    B1_lo = s_lo(-beta_th_hi - P11_over_hi, 4)
    C1_lo = s_lo(alpha_th_lo - phi1_over_hi, 4)
    lc_g1_min = float(iv_quad_min_on_unit(np.array([A1_lo]), np.array([B1_lo]), np.array([C1_lo]))[0])
    assert lc_g1_min > 0.0, f"{cert_name}: LeftCorner G1 FAILED: {lc_g1_min}"

    if zero_both:
        S11_over_hi = s_hi(S[1, 1] / hg1_lo, 4)
        w1_over_hi = s_hi(w[1] / hg1_lo, 4)
        lin_lo_c = s_lo(s_lo((oml_lo if phi[1] >= 0 else oml_hi) * phi1_over_lo, 4) - s_hi(p_lim * w1_over_hi, 4) - 0.5, 4)
        if mode in ("Lfl", "cs"):
            lin_lo_c = s_lo(lin_lo_c + s_lo(0.5 * Lfl_cert, 4), 4)
        elif mode == "gt":
            v1_over_hi = s_hi(v[1] / hg1_lo, 4)
            lin_lo_c = s_lo(lin_lo_c - s_hi(0.5 * z_cert, 4) - s_hi(delta * v1_over_hi, 4), 4)
        A2_lo = s_lo(lam + lin_lo_c, 4)
        B2_lo = s_lo(-s_hi(lam * beta_0_hi, 4) + s_lo(oml_lo * P11_over_lo, 4) - S11_over_hi, 4)
        C2_lo = s_lo(s_lo(lam * alpha_0_lo, 4) + lin_lo_c, 4)
        lc_g2_min = float(iv_quad_min_on_unit(np.array([A2_lo]), np.array([B2_lo]), np.array([C2_lo]))[0])
        assert lc_g2_min > 0.0, f"{cert_name}: LeftCorner G2 FAILED: {lc_g2_min}"
    else:
        S_max_hi = s_hi(max(S[0, 0], S[0, 1], S[1, 1]), 4)
        w_max_hi = s_hi(max(w[0], w[1]), 4)
        v_min_lo = s_lo(min(v[0], v[1]), 4)
        phi_term_lo = 0.0 if phi[1] >= 0.0 else s_lo(2.0 * s_lo(oml_hi * phi[1], 4), 4)
        lc_g2_min = s_lo(phi_term_lo - hg1_hi - S_max_hi - s_hi(2.0 * p_lim * w_max_hi, 4)
                         + s_lo(z_cert * s_lo(Hc - hg1_hi, 4), 4)
                         + s_lo(2.0 * s_lo(Hc - hg1_hi, 4) * v_min_lo, 4), 8)
        assert lc_g2_min > 0.0, f"{cert_name}: LeftCorner chi G2 FAILED: {lc_g2_min}"

    # REGION E: Right Corner [gm2, 1]^2 (gm2 <= x <= y <= 1)
    if zero_both:
        v_r0 = s_lo(-phi[-2], 4)
        v_r1 = s_lo(s_lo(th * hgm2_lo, 4) - s_hi(2.0 * phi[-2], 4) - P[-2, -2], 4)
        rc_g1_min = min(v_r0, v_r1)
        assert rc_g1_min > 0.0, f"{cert_name}: RightCorner G1 FAILED: {v_r0}, {v_r1}"

        # Concavity of y(t) = 1 - h^{-1}(t*h(gm2)) => x(tx) >= 1 - (1-gm2)*tx, y(ty) >= 1 - (1-gm2)*ty
        # => (x-p)*w[-2]*ty + (y-p)*w[-2]*tx >= (1-p)*w[-2]*(tx+ty) - 2*(1-gm2)*w[-2]*tx*ty
        c_lin_lo = s_lo(s_lo((oml_lo if phi[-2] >= 0 else oml_hi) * phi[-2], 4)
                        - s_hi(0.5 * hgm2_hi, 4) + s_lo(s_lo(1.0 - p_lim, 4) * w[-2], 4), 4)
        if mode == "Lfl":
            c_lin_lo = s_lo(c_lin_lo + s_lo(0.5 * Lfl_cert * hgm2_lo, 4), 4)
        elif mode == "cs":
            c_lin_lo = s_lo(c_lin_lo + s_lo(0.5 * Lfl_cert * hgm2_lo, 4)
                            - s_hi(0.5 * z_cert * s_hi(1.0 - t0, 4) * hgm2_hi, 4), 4)
        elif mode == "gt":
            c_lin_lo = s_lo(c_lin_lo - s_hi(0.5 * z_cert * hgm2_hi, 4) - s_hi(delta * v[-2], 4), 4)
        c_q_lo = s_lo(s_lo(oml_lo * P[-2, -2], 4) - S[-2, -2]
                      - s_hi(2.0 * s_hi(1.0 - gm2, 4) * w[-2], 4), 4)
        rc_g2_min = min(c_lin_lo, s_lo(2.0 * c_lin_lo, 4), s_lo(2.0 * c_lin_lo + c_q_lo, 4))
        assert rc_g2_min > 0.0, f"{cert_name}: RightCorner G2 FAILED: {rc_g2_min}"
    else:
        c00 = s_lo(-(P[-1, -1] + 2.0 * phi[-1]), 8)
        d_lin = s_hi((P[-2, -1] - P[-1, -1]) + (phi[-2] - phi[-1]), 8)
        d_q = s_hi(P[-2, -2] - 2.0 * P[-2, -1] + P[-1, -1], 8)
        f_00 = c00; f_10 = s_lo(c00 - d_lin, 4)
        B_diag = s_lo(s_lo(th * hgm2_lo, 4) - s_hi(2.0 * d_lin, 4), 4)
        C_diag = s_lo(-d_q, 4)
        f_diag_min = float(iv_quad_min_on_unit(np.array([c00]), np.array([B_diag]), np.array([C_diag]))[0])
        rc_g1_min = min(f_00, f_10, f_diag_min)
        assert rc_g1_min >= 0.0, f"{cert_name}: chi84 RightCorner G1 FAILED: {f_00}, {f_10}, {f_diag_min}"

        # Exact symmetric bilinear lower bound F(tx, ty) = c00 + c1*(tx+ty) + c11*tx*ty on 0 <= ty <= tx <= 1!
        # Using concavity x(tx) >= 1 - (1-gm2)*tx, y(ty) >= 1 - (1-gm2)*ty and R0 >= 0.
        def s_mul_iv(a0, a1, b0, b1):
            p1, p2, p3, p4 = a0*b0, a0*b1, a1*b0, a1*b1
            return s_lo(min(p1, p2, p3, p4), 2), s_hi(max(p1, p2, p3, p4), 2)
        def s_add_iv(a0, a1, b0, b1): return s_lo(a0 + b0, 2), s_hi(a1 + b1, 2)
        def s_sub_iv(a0, a1, b0, b1): return s_lo(a0 - b1, 2), s_hi(a1 - b0, 2)

        dP1_0, dP1_1 = s_sub_iv(P[-2,-1], P[-2,-1], P[-1,-1], P[-1,-1])
        dP2_0, dP2_1 = s_sub_iv(*s_sub_iv(P[-2,-2], P[-2,-2], *s_mul_iv(2.0, 2.0, P[-2,-1], P[-2,-1])), -P[-1,-1], -P[-1,-1])
        dph_0, dph_1 = s_sub_iv(phi[-2], phi[-2], phi[-1], phi[-1])
        dS1_0, dS1_1 = s_sub_iv(S[-2,-1], S[-2,-1], S[-1,-1], S[-1,-1])
        dS2_0, dS2_1 = s_sub_iv(*s_sub_iv(S[-2,-2], S[-2,-2], *s_mul_iv(2.0, 2.0, S[-2,-1], S[-2,-1])), -S[-1,-1], -S[-1,-1])
        dw_0, dw_1 = s_sub_iv(w[-2], w[-2], w[-1], w[-1])
        dv_0, dv_1 = s_sub_iv(v[-2], v[-2], v[-1], v[-1])
        omp_0, omp_1 = s_lo(1.0 - p_lim, 2), s_hi(1.0 - p_lim, 2)
        omgm_0, omgm_1 = s_lo(1.0 - gm2, 2), s_hi(1.0 - gm2, 2)

        # c00: (1-lam)*(P[-1,-1] + 2*phi[-1]) - S[-1,-1] + 2*(1-p_lim)*w[-1] + z_cert*Hc + 2*Hc*v[-1]
        p00_0, p00_1 = s_add_iv(P[-1,-1], P[-1,-1], s_lo(2.0*phi[-1], 2), s_hi(2.0*phi[-1], 2))
        c00_lo = s_lo(
            s_mul_iv(oml_lo, oml_hi, p00_0, p00_1)[0] - S[-1,-1]
            + s_mul_iv(s_lo(2.0*omp_0, 2), s_hi(2.0*omp_1, 2), w[-1], w[-1])[0]
            + s_lo(z_cert * Hc, 4) + s_lo(2.0 * Hc * v[-1], 4), 8)

        # c1: (1-lam)*(dP1 + dph) - 0.5*(1 - Lfl_cert + z_cert)*hgm2 - dS1
        #     + (1-p_lim)*dw - (1-gm2)*w[-1] + Hc*dv - hgm2*v[-1]
        dp1_0, dp1_1 = s_add_iv(dP1_0, dP1_1, dph_0, dph_1)
        ch_hi = s_hi(0.5 * s_hi(1.0 - Lfl_cert + z_cert, 4) * hgm2_hi, 4)
        c1_lo = s_lo(
            s_mul_iv(oml_lo, oml_hi, dp1_0, dp1_1)[0] - ch_hi - dS1_1
            + s_mul_iv(omp_0, omp_1, dw_0, dw_1)[0]
            - s_mul_iv(omgm_0, omgm_1, w[-1], w[-1])[1]
            + s_mul_iv(Hc, Hc, dv_0, dv_1)[0]
            - s_mul_iv(hgm2_lo, hgm2_hi, v[-1], v[-1])[1], 8)

        # c11: (1-lam)*dP2 - dS2 - 2*(1-gm2)*dw - 2*hgm2*dv
        c11_lo = s_lo(
            s_mul_iv(oml_lo, oml_hi, dP2_0, dP2_1)[0] - dS2_1
            - s_mul_iv(s_lo(2.0*omgm_0, 2), s_hi(2.0*omgm_1, 2), dw_0, dw_1)[1]
            - s_mul_iv(s_lo(2.0*hgm2_lo, 2), s_hi(2.0*hgm2_hi, 2), dv_0, dv_1)[1], 8)

        f2_10 = s_lo(c00_lo + c1_lo, 4)
        f2_diag = float(iv_quad_min_on_unit(np.array([c00_lo]), np.array([s_lo(2.0 * c1_lo, 2)]), np.array([c11_lo]))[0])
        rc_g2_min = min(f2_10, f2_diag)
        assert rc_g2_min > 0.0, f"{cert_name}: chi84 RightCorner G2 FAILED: c00={c00_lo}, c1={c1_lo}, c11={c11_lo}, min={rc_g2_min}"

    # REGION D: Top-Left Corner [0, g1] x [gm2, 1]
    # Exact concavity: x <= g1 * s^2 => R_gamma(x,y) >= (1 - gamma*g1*s^2)*h(gm2)*t, affine in t in [0,1]!
    if zero_both:
        cs1 = s_lo(-phi[1], 4)
        ct1 = s_lo(hgm2_lo - phi[-2], 4)
        cst1 = s_lo(-P[1, -2], 4)
        cs1_at_t1 = s_lo(cs1 - s_hi(omt_hi * s_hi(g1 * hgm2_hi, 4), 4), 4)
        assert cs1 > 0.0, f"{cert_name}: TopLeft G1 cs1 <= 0: {cs1}"
        tl_g1_min = min(cs1, float(iv_quad_min_on_unit(np.array([ct1]), np.array([cst1]), np.array([cs1_at_t1]))[0]))
        assert tl_g1_min > 0.0, f"{cert_name}: TopLeft G1 FAILED: {tl_g1_min}"

        cs2_t0 = s_lo(s_lo((oml_lo if phi[1] >= 0 else oml_hi) * phi[1], 4)
                      - s_hi(0.5 * hg1_hi, 4) + s_lo(s_lo(1.0 - p_lim, 4) * w[1], 4), 4)
        cs2_t1_base = s_lo(s_lo((oml_lo if phi[1] >= 0 else oml_hi) * phi[1], 4)
                           - s_hi(0.5 * hg1_hi, 4) + s_lo(s_lo(gm2 - p_lim, 4) * w[1], 4)
                           - s_hi(lam * s_hi(g1 * hgm2_hi, 4), 4), 4)
        ct2 = s_lo(s_lo(lam * hgm2_lo, 4)
                   + s_lo((oml_lo if phi[-2] >= 0 else oml_hi) * phi[-2], 4)
                   - s_hi(0.5 * hgm2_hi, 4) - s_hi(p_lim * w[-2], 4), 4)
        if mode == "Lfl":
            cs2_t0 = s_lo(cs2_t0 + s_lo(0.5 * Lfl_cert * hg1_lo, 4), 4)
            cs2_t1_base = s_lo(cs2_t1_base + s_lo(0.5 * Lfl_cert * hg1_lo, 4), 4)
            ct2 = s_lo(ct2 + s_lo(0.5 * Lfl_cert * hgm2_lo, 4), 4)
        elif mode == "cs":
            cs2_t0 = s_lo(cs2_t0 + s_lo(0.5 * Lfl_cert * hg1_lo, 4), 4)
            cs2_t1_base = s_lo(cs2_t1_base + s_lo(0.5 * Lfl_cert * hg1_lo, 4), 4)
            ct2 = s_lo(ct2 + s_lo(0.5 * Lfl_cert * hgm2_lo, 4) - s_hi(0.5 * z_cert * s_hi(1.0 - t0, 4) * hgm2_hi, 4), 4)
        elif mode == "gt":
            cs2_t0 = s_lo(cs2_t0 - s_hi(0.5 * z_cert * hg1_hi, 4) - s_hi(delta * v[1], 4), 4)
            cs2_t1_base = s_lo(cs2_t1_base - s_hi(0.5 * z_cert * hg1_hi, 4) - s_hi(delta * v[1], 4), 4)
            ct2 = s_lo(ct2 - s_hi(0.5 * z_cert * hgm2_hi, 4) - s_hi(delta * v[-2], 4), 4)
        cst2 = s_lo(s_lo((oml_lo if P[1, -2] >= 0 else oml_hi) * P[1, -2], 4) - S[1, -2], 4)
        assert cs2_t0 > 0.0, f"{cert_name}: TopLeft G2 cs2_t0 <= 0: {cs2_t0}"
        tl_g2_min = min(cs2_t0, float(iv_quad_min_on_unit(np.array([ct2]), np.array([cst2]), np.array([cs2_t1_base]))[0]))
        assert tl_g2_min > 0.0, f"{cert_name}: TopLeft G2 FAILED: {tl_g2_min}"
    else:
        # Exact affine-in-t, quadratic-in-s lower bound on TopLeft [0, g1] x [gm2, 1]!
        # Using R_th >= 0, R_0 >= 0, x >= 0, and y(t) >= (1-t)*1 + t*gm2 (concavity of y(t)).
        def s_mul_iv(a0, a1, b0, b1):
            p1, p2, p3, p4 = a0*b0, a0*b1, a1*b0, a1*b1
            return s_lo(min(p1, p2, p3, p4), 2), s_hi(max(p1, p2, p3, p4), 2)
        def s_sub_iv(a0, a1, b0, b1): return s_lo(a0 - b1, 2), s_hi(a1 - b0, 2)

        # G1 >= -(P(x,y) + phi(x) + phi(y)), affine in t, quadratic in s:
        g1_t0 = float(iv_quad_min_on_unit(np.array([s_lo(-phi[-1], 2)]), np.array([s_lo(-P[1, -1], 2)]), np.array([s_lo(-phi[1], 2)]))[0])
        g1_t1 = float(iv_quad_min_on_unit(np.array([s_lo(-phi[-2], 2)]), np.array([s_lo(-P[1, -2], 2)]), np.array([s_lo(-phi[1], 2)]))[0])
        tl_g1_min = min(g1_t0, g1_t1)

        # G2 at t=0 (y=1) and t=1 (y=gm2), quadratic in s:
        dw_x0, dw_x1 = s_sub_iv(w[1], w[1], w[0], w[0])
        dv_x0, dv_x1 = s_sub_iv(v[1], v[1], v[0], v[0])
        ch_coeff_hi = s_hi(0.5 * s_hi(1.0 - Lfl_cert + z_cert, 4), 4)
        omp0, omp1 = s_lo(1.0 - p_lim, 2), s_hi(1.0 - p_lim, 2)
        gmp0, gmp1 = s_lo(gm2 - p_lim, 2), s_hi(gm2 - p_lim, 2)
        Hm_hgm0, Hm_hgm1 = s_lo(Hc - hgm2_hi, 2), s_hi(Hc - hgm2_lo, 2)

        A0_lo = s_lo(
            s_mul_iv(oml_lo, oml_hi, phi[-1], phi[-1])[0] - S[0, -1]
            - s_hi(p_lim * w[-1], 4) + s_lo(omp0 * w[0], 4)
            + s_lo(z_cert * Hc, 4) + s_lo(Hc * s_lo(v[0] + v[-1], 2), 4), 8)
        B0_lo = s_lo(s_mul_iv(oml_lo, oml_hi, P[1, -1], P[1, -1])[0] - s_hi(S[1, -1] - S[0, -1], 2), 8)
        C0_lo = s_lo(
            s_mul_iv(oml_lo, oml_hi, phi[1], phi[1])[0] - s_hi(ch_coeff_hi * hg1_hi, 4)
            + s_mul_iv(omp0, omp1, dw_x0, dw_x1)[0]
            + s_mul_iv(Hc, Hc, dv_x0, dv_x1)[0] - s_hi(hg1_hi * v[-1], 4), 8)

        A1_lo = s_lo(
            s_mul_iv(oml_lo, oml_hi, phi[-2], phi[-2])[0] - s_hi(ch_coeff_hi * hgm2_hi, 4) - S[0, -2]
            - s_hi(p_lim * w[-2], 4) + s_lo(gmp0 * w[0], 4)
            + s_lo(z_cert * Hc, 4) + s_lo(Hc * v[-2], 4) + s_lo(Hm_hgm0 * v[0], 4), 8)
        B1_lo = s_lo(s_mul_iv(oml_lo, oml_hi, P[1, -2], P[1, -2])[0] - s_hi(S[1, -2] - S[0, -2], 2), 8)
        C1_lo = s_lo(
            s_mul_iv(oml_lo, oml_hi, phi[1], phi[1])[0] - s_hi(ch_coeff_hi * hg1_hi, 4)
            + s_mul_iv(gmp0, gmp1, dw_x0, dw_x1)[0]
            + s_mul_iv(Hm_hgm0, Hm_hgm1, dv_x0, dv_x1)[0] - s_hi(hg1_hi * v[-2], 4), 8)

        g2_t0 = float(iv_quad_min_on_unit(np.array([A0_lo]), np.array([B0_lo]), np.array([C0_lo]))[0])
        g2_t1 = float(iv_quad_min_on_unit(np.array([A1_lo]), np.array([B1_lo]), np.array([C1_lo]))[0])
        tl_g2_min = min(g2_t0, g2_t1)
        assert tl_g1_min > 0.0 and tl_g2_min > 0.0, f"{cert_name}: chi84 TopLeft FAILED: {tl_g1_min}, {tl_g2_min}"

    def eval_t_1d_iv(z0, z1, idx_cell):
        ga, gb = float(g[idx_cell]), float(g[idx_cell + 1])
        use_h = (gb <= lin_lo + 1e-12) or (ga >= lin_hi - 1e-12)
        if not use_h:
            d0 = s_lo(gb - ga, 2); d1 = s_hi(gb - ga, 2)
            t0v = np.clip(rd_lo(rd_lo(z0 - ga) / d1), 0.0, 1.0)
            t1v = np.clip(rd_hi(rd_hi(z1 - ga) / d0), 0.0, 1.0)
            return t0v, t1v, np.full_like(z0, s_lo(1.0 / d1, 2)), np.full_like(z0, s_hi(1.0 / d0, 2))
        ha0, ha1 = float(hg_lo[idx_cell]), float(hg_hi[idx_cell])
        hb0, hb1 = float(hg_lo[idx_cell + 1]), float(hg_hi[idx_cell + 1])
        hz0, hz1 = iv_h(z0, z1); hp0, hp1 = iv_hprime(z0, z1)
        if gb <= lin_lo + 1e-12:
            d0 = s_lo(hb0 - ha1, 2); d1 = s_hi(hb1 - ha0, 2)
            t0v = np.clip(rd_lo(np.maximum(rd_lo(hz0 - ha1), 0.0) / d1), 0.0, 1.0)
            t1v = np.clip(rd_hi(np.maximum(rd_hi(hz1 - ha0), 0.0) / d0), 0.0, 1.0)
            return t0v, t1v, rd_lo(hp0 / d1), rd_hi(hp1 / d0)
        d0 = s_lo(ha0 - hb1, 2); d1 = s_hi(ha1 - hb0, 2)
        t0v = np.clip(rd_lo(np.maximum(rd_lo(ha0 - hz1), 0.0) / d1), 0.0, 1.0)
        t1v = np.clip(rd_hi(np.maximum(rd_hi(ha1 - hz0), 0.0) / d0), 0.0, 1.0)
        return t0v, t1v, rd_lo((-hp1) / d1), rd_hi((-hp0) / d0)

    # REGION B: Left Strip [0, g1] x [g1, gm2] (with 1D centered-form IV for A1(y)=G1(0,y) and A2(y)=G2(0,y))
    ls_g1_min = 1e9; ls_g2_min = 1e9; ls_boxes = 0

    def eval_ls_A(y0v, y1v, b, need_grad=True):
        ty0, ty1, dty0, dty1 = eval_t_1d_iv(y0v, y1v, b)
        omty0, omty1 = rd_lo(1.0 - ty1), rd_hi(1.0 - ty0)
        hy0, hy1 = iv_h(y0v, y1v)

        def lin1(c0, c1):
            v0, v1 = iv_add(*iv_scale(c0, omty0, omty1), *iv_scale(c1, ty0, ty1))
            if not need_grad:
                return v0, v1, None, None
            dc = float(c1) - float(c0)
            dv0, dv1 = iv_mul(np.full_like(dty0, s_lo(dc, 2)), np.full_like(dty0, s_hi(dc, 2)), dty0, dty1)
            return v0, v1, dv0, dv1

        Sy0_0, Sy0_1, dSy0_0, dSy0_1 = lin1(S[0, b], S[0, b + 1])
        phy0, phy1, dphy0, dphy1 = lin1(phi[b], phi[b + 1])
        wy0, wy1, dwy0, dwy1 = lin1(w[b], w[b + 1])
        vy0, vy1, dvy0, dvy1 = lin1(v[b], v[b + 1])

        A1_lo = rd_lo(hy0 - phy1, 2)
        ymp0, ymp1 = rd_lo(y0v - p_lim), rd_hi(y1v - p_lim)
        oml0_a = np.full_like(y0v, oml_lo); oml1_a = np.full_like(y0v, oml_hi)
        A2_lo = rd_lo(rd_lo(lam * hy0) + iv_mul(oml0_a, oml1_a, phy0, phy1)[0]
                      - rd_hi(0.5 * hy1) - Sy0_1 - rd_hi(p_lim * wy1) + iv_scale(w[0], ymp0, ymp1)[0], 8)
        if mode == "Lfl":
            A2_lo = rd_lo(A2_lo + rd_lo(0.5 * Lfl_cert * hy0))
        elif mode == "cs":
            psiy_hi = np.zeros_like(y0v) if g[b + 1] <= t0 + 1e-12 else rd_hi(rd_hi(np.maximum(0.0, y1v - t0)) * hy1)
            A2_lo = rd_lo(A2_lo + rd_lo(0.5 * Lfl_cert * hy0) - rd_hi(0.5 * z_cert * psiy_hi))
        elif mode == "gt":
            A2_lo = rd_lo(A2_lo - rd_hi(0.5 * z_cert * hy1) - rd_hi(delta * vy1))
        elif mode == "chi":
            hymH0, hymH1 = rd_lo(hy0 - Hc), rd_hi(hy1 - Hc)
            A2_lo = rd_lo(A2_lo + rd_lo(0.5 * Lfl_cert * hy0) + rd_lo(z_cert * rd_lo(Hc - rd_hi(0.5 * hy1)))
                          + rd_lo(Hc * vy0) - iv_scale(v[0], hymH0, hymH1)[1], 8)

        if not need_grad:
            return A1_lo, A2_lo

        hpy0, hpy1 = iv_hprime(y0v, y1v)
        dA1_0, dA1_1 = iv_sub(hpy0, hpy1, dphy0, dphy1)
        c_lam = lam - 0.5
        dA2_0, dA2_1 = iv_mul(np.full_like(y0v, s_lo(c_lam, 2)), np.full_like(y0v, s_hi(c_lam, 2)), hpy0, hpy1)
        dA2_0, dA2_1 = iv_add(dA2_0, dA2_1, *iv_mul(oml0_a, oml1_a, dphy0, dphy1))
        dA2_0, dA2_1 = iv_sub(dA2_0, dA2_1, dSy0_0, dSy0_1)
        dA2_0, dA2_1 = iv_sub(dA2_0, dA2_1, *iv_scale(p_lim, dwy0, dwy1))
        dA2_0, dA2_1 = rd_lo(dA2_0 + w[0]), rd_hi(dA2_1 + w[0])
        if mode == "Lfl":
            dA2_0, dA2_1 = iv_add(dA2_0, dA2_1, *iv_scale(0.5 * Lfl_cert, hpy0, hpy1))
        elif mode == "cs":
            dA2_0, dA2_1 = iv_add(dA2_0, dA2_1, *iv_scale(0.5 * Lfl_cert, hpy0, hpy1))
            if g[b] >= t0 - 1e-12:
                dpsy0, dpsy1 = iv_add(hy0, hy1, *iv_mul(np.maximum(0.0, rd_lo(y0v - t0)), np.maximum(0.0, rd_hi(y1v - t0)), hpy0, hpy1))
                dA2_0, dA2_1 = iv_sub(dA2_0, dA2_1, *iv_scale(0.5 * z_cert, dpsy0, dpsy1))
        elif mode == "gt":
            dA2_0, dA2_1 = iv_sub(dA2_0, dA2_1, *iv_scale(0.5 * z_cert, hpy0, hpy1))
            dA2_0, dA2_1 = iv_sub(dA2_0, dA2_1, *iv_scale(delta, dvy0, dvy1))
        elif mode == "chi":
            ch = 0.5 * (Lfl_cert - z_cert)
            dA2_0, dA2_1 = iv_add(dA2_0, dA2_1, *iv_mul(np.full_like(y0v, s_lo(ch, 4)), np.full_like(y0v, s_hi(ch, 4)), hpy0, hpy1))
            dA2_0, dA2_1 = iv_add(dA2_0, dA2_1, *iv_scale(Hc, dvy0, dvy1))
            dA2_0, dA2_1 = iv_sub(dA2_0, dA2_1, *iv_scale(v[0], hpy0, hpy1))
        return A1_lo, A2_lo, dA1_0, dA1_1, dA2_0, dA2_1, ty0, ty1, omty0, omty1, hy0, hy1, Sy0_0, Sy0_1, vy0, vy1

    for b in range(1, K - 2):
        y0_arr = np.array([g[b]], dtype=np.float64); y1_arr = np.array([g[b + 1]], dtype=np.float64)
        for depth in range(20):
            if len(y0_arr) == 0: break
            (A1_raw, A2_raw, dA1_0, dA1_1, dA2_0, dA2_1,
             ty0, ty1, omty0, omty1, hy0, hy1, Sy0_0, Sy0_1, vy0, vy1) = eval_ls_A(y0_arr, y1_arr, b, True)
            yc = 0.5 * (y0_arr + y1_arr)
            ry = rd_hi(np.maximum(rd_hi(y1_arr - yc), rd_hi(yc - y0_arr)))
            A1_c, A2_c = eval_ls_A(yc, yc, b, False)
            A1_lo = np.maximum(A1_raw, rd_lo(A1_c - rd_hi(ry * np.maximum(np.abs(dA1_0), np.abs(dA1_1))), 4))
            A2_lo = np.maximum(A2_raw, rd_lo(A2_c - rd_hi(ry * np.maximum(np.abs(dA2_0), np.abs(dA2_1))), 4))

            Py0, Py1 = iv_add(*iv_scale(P[1, b], omty0, omty1), *iv_scale(P[1, b+1], ty0, ty1))
            Sy1_0, Sy1_1 = iv_add(*iv_scale(S[1, b], omty0, omty1), *iv_scale(S[1, b+1], ty0, ty1))

            u0_g1 = rd_lo(y0_arr + rd_lo(rd_lo(1.0 - y1_arr) * g1))
            u1_g1 = rd_hi(y1_arr + rd_hi(rd_hi(1.0 - y0_arr) * g1))
            rth0_g1 = rd_lo(y0_arr + rd_lo(omt_lo * rd_lo(1.0 - y1_arr) * g1))
            rth1_g1 = rd_hi(y1_arr + rd_hi(omt_hi * rd_hi(1.0 - y0_arr) * g1))
            hu0, _ = iv_h(u0_g1, u1_g1); hr0, _ = iv_h(rth0_g1, rth1_g1)
            drop0_hi = np.maximum(0.0, rd_hi(hy1 - hu0))
            dropth_hi = np.maximum(0.0, rd_hi(hy1 - hr0))

            omy0_ls, omy1_ls = rd_lo(1.0 - y1_arr), rd_hi(1.0 - y0_arr)
            b_th_hi = rd_hi(2.0 * rd_hi(np.sqrt(rd_hi(omt_hi * rd_hi(omy1_ls * rd_hi(y1_arr * g1)))), 8), 4)
            arg_th_lo = np.maximum(1e-15, rd_lo(1.0 - rd_hi(y1_arr + rd_hi(omt_hi * rd_hi(omy1_ls * g1)))))
            c_th_inner_lo = rd_lo(hg1_lo + rd_lo(g1 * rd_lo(np.log2(arg_th_lo), 16)), 4)
            c_th_lo = np.where(c_th_inner_lo >= 0.0,
                               rd_lo(omt_lo * rd_lo(omy0_ls * c_th_inner_lo)),
                               rd_lo(omt_hi * rd_lo(omy1_ls * c_th_inner_lo)))
            b_0_hi = rd_hi(2.0 * rd_hi(np.sqrt(rd_hi(omy1_ls * rd_hi(y1_arr * g1))), 8), 4)
            arg_0_lo = np.maximum(1e-15, rd_lo(1.0 - rd_hi(y1_arr + rd_hi(omy1_ls * g1))))
            c_0_inner_lo = rd_lo(hg1_lo + rd_lo(g1 * rd_lo(np.log2(arg_0_lo), 16)), 4)
            c_0_lo = np.where(c_0_inner_lo >= 0.0,
                              rd_lo(omy0_ls * c_0_inner_lo),
                              rd_lo(omy1_ls * c_0_inner_lo))

            g1_lo_old = iv_quad_min_on_unit(A1_lo, rd_lo(-Py1), rd_lo(-dropth_hi - phi[1]))
            g1_lo_ana = iv_quad_min_on_unit(A1_lo, rd_lo(-b_th_hi - Py1), rd_lo(c_th_lo - phi[1]))
            g1_lo = np.maximum(g1_lo_old, g1_lo_ana)

            ymp0, ymp1 = rd_lo(y0_arr - p_lim), rd_hi(y1_arr - p_lim)
            dSy0, dSy1 = iv_sub(Sy1_0, Sy1_1, Sy0_0, Sy0_1)
            B2_base = rd_lo(iv_mul(np.full_like(y0_arr, oml_lo), np.full_like(y0_arr, oml_hi), Py0, Py1)[0] - dSy1, 8)
            C2_base = rd_lo(s_lo((oml_lo if phi[1] >= 0 else oml_hi) * phi[1], 4)
                            - s_hi(0.5 * hg1_hi, 4) + iv_scale(w[1] - w[0], ymp0, ymp1)[0], 8)
            B2_lo = B2_base
            C2_lo = rd_lo(C2_base - rd_hi(lam * drop0_hi), 4)
            B2_ana = rd_lo(B2_base - rd_hi(lam * b_0_hi), 4)
            C2_ana = rd_lo(C2_base + rd_lo(lam * c_0_lo), 4)

            C2_add = np.zeros_like(A2_lo)
            if mode in ("Lfl", "cs"):
                C2_add = np.full_like(A2_lo, s_lo(0.5 * Lfl_cert * hg1_lo, 4))
            elif mode == "gt":
                dmy0, dmy1 = rd_lo(delta - hy1), rd_hi(delta - hy0)
                C2_add = rd_lo(-s_hi(0.5 * z_cert * hg1_hi, 4) + rd_lo(hg1_lo * vy0) - iv_scale(v[1], dmy0, dmy1)[1], 4)
            elif mode == "chi":
                hymH0, hymH1 = rd_lo(hy0 - Hc), rd_hi(hy1 - Hc)
                C2_add = rd_lo(s_lo(0.5 * Lfl_cert * hg1_lo, 4) - s_hi(0.5 * z_cert * hg1_hi, 4)
                               - rd_hi(hg1_hi * vy1) - iv_scale(v[1] - v[0], hymH0, hymH1)[1], 8)
            g2_lo_old = iv_quad_min_on_unit(A2_lo, B2_lo, rd_lo(C2_lo + C2_add, 4))
            g2_lo_ana = iv_quad_min_on_unit(A2_lo, B2_ana, rd_lo(C2_ana + C2_add, 4))
            g2_lo = np.maximum(g2_lo_old, g2_lo_ana)

            ok = (g1_lo > 0.0) & (g2_lo > 0.0)
            if np.any(ok):
                ls_g1_min = min(ls_g1_min, float(g1_lo[ok].min()))
                ls_g2_min = min(ls_g2_min, float(g2_lo[ok].min()))
                ls_boxes += int(np.sum(ok))
            bad = ~ok
            if not np.any(bad): y0_arr = np.array([]); break
            ym = 0.5 * (y0_arr[bad] + y1_arr[bad])
            y0_arr = np.concatenate([y0_arr[bad], ym]); y1_arr = np.concatenate([ym, y1_arr[bad]])
        assert len(y0_arr) == 0, f"{cert_name}: LeftStrip b={b} [{g[b]},{g[b+1]}] UNCERTIFIED ({len(y0_arr)})!"

    # REGION C: Right Strip [g1, gm2] x [gm2, 1] (1D centered-form IV in x, exact affine in t=h(y)/h(gm2))
    rs_g1_min = 1e9; rs_g2_min = 1e9; rs_boxes = 0

    def eval_rs_1d(x0v, x1v, a, need_grad=True):
        tx0, tx1, dtx0, dtx1 = eval_t_1d_iv(x0v, x1v, a)
        omtx0, omtx1 = rd_lo(1.0 - tx1), rd_hi(1.0 - tx0)
        hx0, hx1 = iv_h(x0v, x1v)

        def lin1(c0, c1):
            v0, v1 = iv_add(*iv_scale(c0, omtx0, omtx1), *iv_scale(c1, tx0, tx1))
            if not need_grad:
                return v0, v1, None, None
            dc = float(c1) - float(c0)
            dv0, dv1 = iv_mul(np.full_like(dtx0, s_lo(dc, 2)), np.full_like(dtx0, s_hi(dc, 2)), dtx0, dtx1)
            return v0, v1, dv0, dv1

        Pxl0, Pxl1, dPxl0, dPxl1 = lin1(P[a, -1], P[a + 1, -1])
        Pxm0, Pxm1, dPxm0, dPxm1 = lin1(P[a, -2], P[a + 1, -2])
        Sxl0, Sxl1, dSxl0, dSxl1 = lin1(S[a, -1], S[a + 1, -1])
        Sxm0, Sxm1, dSxm0, dSxm1 = lin1(S[a, -2], S[a + 1, -2])
        phx0, phx1, dphx0, dphx1 = lin1(phi[a], phi[a + 1])
        wx0, wx1, dwx0, dwx1 = lin1(w[a], w[a + 1])
        vx0, vx1, dvx0, dvx1 = lin1(v[a], v[a + 1])

        Pph0_0, Pph0_1 = iv_add(Pxl0, Pxl1, rd_lo(phx0 + phi[-1]), rd_hi(phx1 + phi[-1]))
        Pph1_0, Pph1_1 = iv_add(Pxm0, Pxm1, rd_lo(phx0 + phi[-2]), rd_hi(phx1 + phi[-2]))

        # g1_t0(x) = -(P(x,1) + phi(x) + phi[-1])
        g1_0_lo = rd_lo(-Pph0_1, 2)
        # g1_t1(x) = (1 - (1-th)*x)*hgm2_lo - (P(x,gm2) + phi(x) + phi[-2])
        om_omtx0 = rd_lo(1.0 - rd_hi(omt_hi * x1v))
        g1_1_lo = rd_lo(rd_lo(om_omtx0 * hgm2_lo) - Pph1_1, 4)

        xmp0, xmp1 = rd_lo(x0v - p_lim), rd_hi(x1v - p_lim)
        oml0_a = np.full_like(x0v, oml_lo); oml1_a = np.full_like(x0v, oml_hi)
        omlP0_0, _ = iv_mul(oml0_a, oml1_a, Pph0_0, Pph0_1)
        omlP1_0, _ = iv_mul(oml0_a, oml1_a, Pph1_0, Pph1_1)

        g2_0_lo = rd_lo(omlP0_0 - rd_hi(0.5 * hx1) - Sxl1 + rd_lo(s_lo(1.0 - p_lim, 4) * wx0)
                        + iv_scale(w[-1], xmp0, xmp1)[0], 8)
        g2_1_lo = rd_lo(rd_lo(lam * rd_lo(rd_lo(1.0 - x1v) * hgm2_lo)) + omlP1_0
                        - rd_hi(0.5 * rd_hi(hx1 + hgm2_hi)) - Sxm1 + rd_lo(s_lo(gm2 - p_lim, 4) * wx0)
                        + iv_scale(w[-2], xmp0, xmp1)[0], 8)

        if mode == "Lfl":
            g2_0_lo = rd_lo(g2_0_lo + rd_lo(0.5 * Lfl_cert * hx0))
            g2_1_lo = rd_lo(g2_1_lo + rd_lo(0.5 * Lfl_cert * rd_lo(hx0 + hgm2_lo)))
        elif mode == "cs":
            psix_hi = np.zeros_like(x0v) if g[a + 1] <= t0 + 1e-12 else rd_hi(rd_hi(np.maximum(0.0, x1v - t0)) * hx1)
            psiy_t1_hi = s_hi(s_hi(1.0 - t0, 4) * hgm2_hi, 4)
            g2_0_lo = rd_lo(g2_0_lo + rd_lo(0.5 * Lfl_cert * hx0) - rd_hi(0.5 * z_cert * psix_hi))
            g2_1_lo = rd_lo(g2_1_lo + rd_lo(0.5 * Lfl_cert * rd_lo(hx0 + hgm2_lo))
                            - rd_hi(0.5 * z_cert * rd_hi(psix_hi + psiy_t1_hi)))
        elif mode == "gt":
            dmx0, dmx1 = rd_lo(delta - hx1), rd_hi(delta - hx0)
            g2_0_lo = rd_lo(g2_0_lo - rd_hi(0.5 * z_cert * hx1) - iv_scale(v[-1], dmx0, dmx1)[1] - rd_hi(delta * vx1))
            g2_1_lo = rd_lo(g2_1_lo - rd_hi(0.5 * z_cert * rd_hi(hx1 + hgm2_hi))
                            - iv_scale(v[-2], dmx0, dmx1)[1] - rd_hi(s_hi(delta - hgm2_lo, 4) * vx1))
        elif mode == "chi":
            hxmH0, hxmH1 = rd_lo(hx0 - Hc), rd_hi(hx1 - Hc)
            g2_0_lo = rd_lo(g2_0_lo + rd_lo(0.5 * Lfl_cert * hx0) + rd_lo(z_cert * rd_lo(Hc - rd_hi(0.5 * hx1)))
                            - iv_scale(v[-1], hxmH0, hxmH1)[1] + rd_lo(Hc * vx0), 8)
            g2_1_lo = rd_lo(g2_1_lo + rd_lo(0.5 * Lfl_cert * rd_lo(hx0 + hgm2_lo))
                            + rd_lo(z_cert * rd_lo(Hc - rd_hi(0.5 * rd_hi(hx1 + hgm2_hi))))
                            - iv_scale(v[-2], hxmH0, hxmH1)[1] + rd_lo(s_lo(Hc - hgm2_hi, 4) * vx0), 8)

        if not need_grad:
            return g1_0_lo, g1_1_lo, g2_0_lo, g2_1_lo

        hpx0, hpx1 = iv_hprime(x0v, x1v)
        dPph0_0, dPph0_1 = iv_add(dPxl0, dPxl1, dphx0, dphx1)
        dPph1_0, dPph1_1 = iv_add(dPxm0, dPxm1, dphx0, dphx1)

        dg1_0_0, dg1_0_1 = rd_lo(-dPph0_1), rd_hi(-dPph0_0)
        c_g1t1_0 = s_lo(-s_hi(omt_hi * hgm2_lo, 4), 2)
        c_g1t1_1 = s_hi(-s_lo(omt_lo * hgm2_lo, 4), 2)
        dg1_1_0, dg1_1_1 = iv_sub(np.full_like(x0v, c_g1t1_0), np.full_like(x0v, c_g1t1_1), dPph1_0, dPph1_1)

        dg2_0_0, dg2_0_1 = iv_mul(oml0_a, oml1_a, dPph0_0, dPph0_1)
        dg2_0_0, dg2_0_1 = iv_sub(dg2_0_0, dg2_0_1, *iv_scale(0.5, hpx0, hpx1))
        dg2_0_0, dg2_0_1 = iv_sub(dg2_0_0, dg2_0_1, dSxl0, dSxl1)
        dg2_0_0, dg2_0_1 = iv_add(dg2_0_0, dg2_0_1, *iv_scale(s_lo(1.0 - p_lim, 4), dwx0, dwx1))
        dg2_0_0, dg2_0_1 = rd_lo(dg2_0_0 + w[-1]), rd_hi(dg2_0_1 + w[-1])

        c_g2t1 = s_lo(-s_hi(lam * hgm2_lo, 4), 2)
        c_g2t1_hi = s_hi(-s_lo(lam * hgm2_lo, 4), 2)
        dg2_1_0, dg2_1_1 = iv_add(np.full_like(x0v, c_g2t1), np.full_like(x0v, c_g2t1_hi),
                                  *iv_mul(oml0_a, oml1_a, dPph1_0, dPph1_1))
        dg2_1_0, dg2_1_1 = iv_sub(dg2_1_0, dg2_1_1, *iv_scale(0.5, hpx0, hpx1))
        dg2_1_0, dg2_1_1 = iv_sub(dg2_1_0, dg2_1_1, dSxm0, dSxm1)
        dg2_1_0, dg2_1_1 = iv_add(dg2_1_0, dg2_1_1, *iv_scale(s_lo(gm2 - p_lim, 4), dwx0, dwx1))
        dg2_1_0, dg2_1_1 = rd_lo(dg2_1_0 + w[-2]), rd_hi(dg2_1_1 + w[-2])

        if mode == "Lfl":
            add0, add1 = iv_scale(0.5 * Lfl_cert, hpx0, hpx1)
            dg2_0_0, dg2_0_1 = iv_add(dg2_0_0, dg2_0_1, add0, add1)
            dg2_1_0, dg2_1_1 = iv_add(dg2_1_0, dg2_1_1, add0, add1)
        elif mode == "cs":
            add0, add1 = iv_scale(0.5 * Lfl_cert, hpx0, hpx1)
            dg2_0_0, dg2_0_1 = iv_add(dg2_0_0, dg2_0_1, add0, add1)
            dg2_1_0, dg2_1_1 = iv_add(dg2_1_0, dg2_1_1, add0, add1)
            if g[a] >= t0 - 1e-12:
                dps0, dps1 = iv_add(hx0, hx1, *iv_mul(np.maximum(0.0, rd_lo(x0v - t0)), np.maximum(0.0, rd_hi(x1v - t0)), hpx0, hpx1))
                sub0, sub1 = iv_scale(0.5 * z_cert, dps0, dps1)
                dg2_0_0, dg2_0_1 = iv_sub(dg2_0_0, dg2_0_1, sub0, sub1)
                dg2_1_0, dg2_1_1 = iv_sub(dg2_1_0, dg2_1_1, sub0, sub1)
        elif mode == "gt":
            sub0, sub1 = iv_scale(0.5 * z_cert, hpx0, hpx1)
            dg2_0_0, dg2_0_1 = iv_sub(dg2_0_0, dg2_0_1, sub0, sub1)
            dg2_0_0, dg2_0_1 = iv_add(dg2_0_0, dg2_0_1, *iv_scale(v[-1], hpx0, hpx1))
            dg2_0_0, dg2_0_1 = iv_sub(dg2_0_0, dg2_0_1, *iv_scale(delta, dvx0, dvx1))
            dg2_1_0, dg2_1_1 = iv_sub(dg2_1_0, dg2_1_1, sub0, sub1)
            dg2_1_0, dg2_1_1 = iv_add(dg2_1_0, dg2_1_1, *iv_scale(v[-2], hpx0, hpx1))
            dg2_1_0, dg2_1_1 = iv_sub(dg2_1_0, dg2_1_1, *iv_scale(s_hi(delta - hgm2_lo, 4), dvx0, dvx1))
        elif mode == "chi":
            c_h = 0.5 * (Lfl_cert - z_cert)
            ch0, ch1 = s_lo(c_h, 4), s_hi(c_h, 4)
            add0, add1 = iv_mul(np.full_like(x0v, ch0), np.full_like(x0v, ch1), hpx0, hpx1)
            dg2_0_0, dg2_0_1 = iv_add(dg2_0_0, dg2_0_1, add0, add1)
            dg2_0_0, dg2_0_1 = iv_sub(dg2_0_0, dg2_0_1, *iv_scale(v[-1], hpx0, hpx1))
            dg2_0_0, dg2_0_1 = iv_add(dg2_0_0, dg2_0_1, *iv_scale(Hc, dvx0, dvx1))
            dg2_1_0, dg2_1_1 = iv_add(dg2_1_0, dg2_1_1, add0, add1)
            dg2_1_0, dg2_1_1 = iv_sub(dg2_1_0, dg2_1_1, *iv_scale(v[-2], hpx0, hpx1))
            dg2_1_0, dg2_1_1 = iv_add(dg2_1_0, dg2_1_1, *iv_scale(s_lo(Hc - hgm2_hi, 4), dvx0, dvx1))

        return g1_0_lo, g1_1_lo, g2_0_lo, g2_1_lo, dg1_0_0, dg1_0_1, dg1_1_0, dg1_1_1, dg2_0_0, dg2_0_1, dg2_1_0, dg2_1_1

    for a in range(1, K - 2):
        x0_arr = np.array([g[a]], dtype=np.float64); x1_arr = np.array([g[a + 1]], dtype=np.float64)
        for depth in range(20):
            if len(x0_arr) == 0: break
            (g1_0_r, g1_1_r, g2_0_r, g2_1_r,
             d10_0, d10_1, d11_0, d11_1, d20_0, d20_1, d21_0, d21_1) = eval_rs_1d(x0_arr, x1_arr, a, True)
            xc = 0.5 * (x0_arr + x1_arr)
            rx = rd_hi(np.maximum(rd_hi(x1_arr - xc), rd_hi(xc - x0_arr)))
            g1_0_c, g1_1_c, g2_0_c, g2_1_c = eval_rs_1d(xc, xc, a, False)

            g1_t0 = np.maximum(g1_0_r, rd_lo(g1_0_c - rd_hi(rx * np.maximum(np.abs(d10_0), np.abs(d10_1))), 4))
            g1_t1 = np.maximum(g1_1_r, rd_lo(g1_1_c - rd_hi(rx * np.maximum(np.abs(d11_0), np.abs(d11_1))), 4))
            g2_t0 = np.maximum(g2_0_r, rd_lo(g2_0_c - rd_hi(rx * np.maximum(np.abs(d20_0), np.abs(d20_1))), 4))
            g2_t1 = np.maximum(g2_1_r, rd_lo(g2_1_c - rd_hi(rx * np.maximum(np.abs(d21_0), np.abs(d21_1))), 4))

            g1_lo = np.minimum(g1_t0, g1_t1)
            g2_lo = np.minimum(g2_t0, g2_t1)

            ok = (g1_lo > 0.0) & (g2_lo > 0.0)
            if np.any(ok):
                rs_g1_min = min(rs_g1_min, float(g1_lo[ok].min()))
                rs_g2_min = min(rs_g2_min, float(g2_lo[ok].min()))
                rs_boxes += int(np.sum(ok))
            bad = ~ok
            if not np.any(bad): x0_arr = np.array([]); break
            xm = 0.5 * (x0_arr[bad] + x1_arr[bad])
            x0_arr = np.concatenate([x0_arr[bad], xm]); x1_arr = np.concatenate([xm, x1_arr[bad]])
        assert len(x0_arr) == 0, f"{cert_name}: RightStrip a={a} [{g[a]},{g[a+1]}] UNCERTIFIED ({len(x0_arr)})!"

    # REGION A: Interior [g1, gm2]^2 (1 <= a <= b <= K-3, x <= y)
    # Centered-form (1st-order Taylor / Mean Value Form) 2D outward-rounded interval arithmetic
    def eval_val_and_grad(x0, x1, y0, y1, a, b, need_grad=True):
        tx0, tx1, dtx0, dtx1 = eval_t_1d_iv(x0, x1, a)
        ty0, ty1, dty0, dty1 = eval_t_1d_iv(y0, y1, b)
        omtx0, omtx1 = rd_lo(1.0 - tx1), rd_hi(1.0 - tx0)
        omty0, omty1 = rd_lo(1.0 - ty1), rd_hi(1.0 - ty0)

        def eval_1d(arr, om0, om1, t0v, t1v, dt0, dt1, idx_c):
            v0, v1 = iv_add(*iv_scale(arr[idx_c], om0, om1), *iv_scale(arr[idx_c + 1], t0v, t1v))
            if not need_grad:
                return v0, v1, None, None
            da = float(arr[idx_c + 1]) - float(arr[idx_c])
            da0, da1 = s_lo(da, 2), s_hi(da, 2)
            dv0, dv1 = iv_mul(np.full_like(dt0, da0), np.full_like(dt0, da1), dt0, dt1)
            return v0, v1, dv0, dv1

        def eval_2d(M):
            m00, m01, m10, m11 = float(M[a, b]), float(M[a, b+1]), float(M[a+1, b]), float(M[a+1, b+1])
            row0_0, row0_1 = iv_add(*iv_scale(m00, omty0, omty1), *iv_scale(m01, ty0, ty1))
            row1_0, row1_1 = iv_add(*iv_scale(m10, omty0, omty1), *iv_scale(m11, ty0, ty1))
            val0, val1 = iv_add(*iv_mul(omtx0, omtx1, row0_0, row0_1), *iv_mul(tx0, tx1, row1_0, row1_1))
            if not need_grad:
                return val0, val1, None, None, None, None
            dx_y_0, dx_y_1 = iv_sub(row1_0, row1_1, row0_0, row0_1)
            dMx0, dMx1 = iv_mul(dtx0, dtx1, dx_y_0, dx_y_1)
            col0_0, col0_1 = iv_add(*iv_scale(m00, omtx0, omtx1), *iv_scale(m10, tx0, tx1))
            col1_0, col1_1 = iv_add(*iv_scale(m01, omtx0, omtx1), *iv_scale(m11, tx0, tx1))
            dy_x_0, dy_x_1 = iv_sub(col1_0, col1_1, col0_0, col0_1)
            dMy0, dMy1 = iv_mul(dty0, dty1, dy_x_0, dy_x_1)
            return val0, val1, dMx0, dMx1, dMy0, dMy1

        P0, P1, dPx0, dPx1, dPy0, dPy1 = eval_2d(P)
        S0, S1, dSx0, dSx1, dSy0, dSy1 = eval_2d(S)
        phx0, phx1, dphx0, dphx1 = eval_1d(phi, omtx0, omtx1, tx0, tx1, dtx0, dtx1, a)
        phy0, phy1, dphy0, dphy1 = eval_1d(phi, omty0, omty1, ty0, ty1, dty0, dty1, b)
        wx0, wx1, dwx0, dwx1 = eval_1d(w, omtx0, omtx1, tx0, tx1, dtx0, dtx1, a)
        wy0, wy1, dwy0, dwy1 = eval_1d(w, omty0, omty1, ty0, ty1, dty0, dty1, b)
        vx0, vx1, dvx0, dvx1 = eval_1d(v, omtx0, omtx1, tx0, tx1, dtx0, dtx1, a)
        vy0, vy1, dvy0, dvy1 = eval_1d(v, omty0, omty1, ty0, ty1, dty0, dty1, b)

        hx0, hx1 = iv_h(x0, x1); hy0, hy1 = iv_h(y0, y1)
        omx0, omx1 = rd_lo(1.0 - x1), rd_hi(1.0 - x0)
        omy0, omy1 = rd_lo(1.0 - y1), rd_hi(1.0 - y0)

        u0_0 = np.clip(rd_lo(y0 + rd_lo(omy0 * x0)), 1e-15, 1.0 - 1e-15)
        u0_1 = np.clip(rd_hi(y1 + rd_hi(omy1 * x1)), 1e-15, 1.0 - 1e-15)
        R0_0, R0_1 = iv_h(u0_0, u0_1)

        rth_0 = np.clip(rd_lo(y0 + rd_lo(omt_lo * rd_lo(omy0 * x0))), 1e-15, 1.0 - 1e-15)
        rth_1 = np.clip(rd_hi(y1 + rd_hi(omt_hi * rd_hi(omy1 * x1))), 1e-15, 1.0 - 1e-15)
        Rth_0, Rth_1 = iv_h(rth_0, rth_1)

        Pph0, Pph1 = iv_add(P0, P1, *iv_add(phx0, phx1, phy0, phy1))
        g1_0, g1_1 = iv_sub(Rth_0, Rth_1, Pph0, Pph1)

        omlPph0, omlPph1 = iv_mul(np.full_like(x0, oml_lo), np.full_like(x0, oml_hi), Pph0, Pph1)
        lamR0_0, lamR0_1 = iv_scale(lam, R0_0, R0_1)
        havg0, havg1 = iv_scale(0.5, *iv_add(hx0, hx1, hy0, hy1))
        pmx0, pmx1 = rd_lo(p_lim - x1), rd_hi(p_lim - x0)
        pmy0, pmy1 = rd_lo(p_lim - y1), rd_hi(p_lim - y0)
        wterm0, wterm1 = iv_add(*iv_mul(pmx0, pmx1, wy0, wy1), *iv_mul(pmy0, pmy1, wx0, wx1))

        g2_0, g2_1 = iv_add(lamR0_0, lamR0_1, omlPph0, omlPph1)
        g2_0, g2_1 = iv_sub(g2_0, g2_1, havg0, havg1)
        g2_0, g2_1 = iv_sub(g2_0, g2_1, S0, S1)
        g2_0, g2_1 = iv_sub(g2_0, g2_1, wterm0, wterm1)

        if mode == "Lfl":
            g2_0, g2_1 = iv_add(g2_0, g2_1, *iv_scale(Lfl_cert, havg0, havg1))
        elif mode == "cs":
            g2_0, g2_1 = iv_add(g2_0, g2_1, *iv_scale(Lfl_cert, havg0, havg1))
            if g[a] >= t0 - 1e-12:
                psx0, psx1 = iv_mul(np.maximum(0.0, rd_lo(x0 - t0)), np.maximum(0.0, rd_hi(x1 - t0)), hx0, hx1)
            else:
                psx0 = np.zeros_like(x0); psx1 = np.zeros_like(x0)
            if g[b] >= t0 - 1e-12:
                psy0, psy1 = iv_mul(np.maximum(0.0, rd_lo(y0 - t0)), np.maximum(0.0, rd_hi(y1 - t0)), hy0, hy1)
            else:
                psy0 = np.zeros_like(x0); psy1 = np.zeros_like(x0)
            psavg0, psavg1 = iv_scale(0.5, *iv_add(psx0, psx1, psy0, psy1))
            g2_0, g2_1 = iv_sub(g2_0, g2_1, *iv_scale(z_cert, psavg0, psavg1))
        elif mode == "gt":
            g2_0, g2_1 = iv_sub(g2_0, g2_1, *iv_scale(z_cert, havg0, havg1))
            dmx0, dmx1 = rd_lo(delta - hx1), rd_hi(delta - hx0)
            dmy0, dmy1 = rd_lo(delta - hy1), rd_hi(delta - hy0)
            vterm0, vterm1 = iv_add(*iv_mul(dmx0, dmx1, vy0, vy1), *iv_mul(dmy0, dmy1, vx0, vx1))
            g2_0, g2_1 = iv_sub(g2_0, g2_1, vterm0, vterm1)
        elif mode == "chi":
            g2_0, g2_1 = iv_add(g2_0, g2_1, *iv_scale(Lfl_cert, havg0, havg1))
            hmH0, hmH1 = rd_lo(havg0 - Hc), rd_hi(havg1 - Hc)
            g2_0, g2_1 = iv_sub(g2_0, g2_1, *iv_scale(z_cert, hmH0, hmH1))
            hxmH0, hxmH1 = rd_lo(hx0 - Hc), rd_hi(hx1 - Hc)
            hymH0, hymH1 = rd_lo(hy0 - Hc), rd_hi(hy1 - Hc)
            vterm0, vterm1 = iv_add(*iv_mul(hxmH0, hxmH1, vy0, vy1), *iv_mul(hymH0, hymH1, vx0, vx1))
            g2_0, g2_1 = iv_sub(g2_0, g2_1, vterm0, vterm1)

        if not need_grad:
            return g1_0, g2_0

        hpx0, hpx1 = iv_hprime(x0, x1); hpy0, hpy1 = iv_hprime(y0, y1)
        hp_u0_0, hp_u0_1 = iv_hprime(u0_0, u0_1)
        hp_rth_0, hp_rth_1 = iv_hprime(rth_0, rth_1)

        dR0x0, dR0x1 = iv_mul(hp_u0_0, hp_u0_1, omy0, omy1)
        dR0y0, dR0y1 = iv_mul(hp_u0_0, hp_u0_1, omx0, omx1)

        omt_omy0, omt_omy1 = iv_mul(np.full_like(x0, omt_lo), np.full_like(x0, omt_hi), omy0, omy1)
        dRthx0, dRthx1 = iv_mul(hp_rth_0, hp_rth_1, omt_omy0, omt_omy1)
        om_omtx0 = rd_lo(1.0 - rd_hi(omt_hi * x1)); om_omtx1 = rd_hi(1.0 - rd_lo(omt_lo * x0))
        dRthy0, dRthy1 = iv_mul(hp_rth_0, hp_rth_1, om_omtx0, om_omtx1)

        dPphx0, dPphx1 = iv_add(dPx0, dPx1, dphx0, dphx1)
        dPphy0, dPphy1 = iv_add(dPy0, dPy1, dphy0, dphy1)
        dg1x0, dg1x1 = iv_sub(dRthx0, dRthx1, dPphx0, dPphx1)
        dg1y0, dg1y1 = iv_sub(dRthy0, dRthy1, dPphy0, dPphy1)

        dg2x0, dg2x1 = iv_add(*iv_scale(lam, dR0x0, dR0x1), *iv_mul(np.full_like(x0, oml_lo), np.full_like(x0, oml_hi), dPphx0, dPphx1))
        dg2x0, dg2x1 = iv_sub(dg2x0, dg2x1, *iv_scale(0.5, hpx0, hpx1))
        dg2x0, dg2x1 = iv_sub(dg2x0, dg2x1, dSx0, dSx1)
        dg2x0, dg2x1 = iv_add(dg2x0, dg2x1, wy0, wy1)
        dg2x0, dg2x1 = iv_sub(dg2x0, dg2x1, *iv_mul(pmy0, pmy1, dwx0, dwx1))

        dg2y0, dg2y1 = iv_add(*iv_scale(lam, dR0y0, dR0y1), *iv_mul(np.full_like(x0, oml_lo), np.full_like(x0, oml_hi), dPphy0, dPphy1))
        dg2y0, dg2y1 = iv_sub(dg2y0, dg2y1, *iv_scale(0.5, hpy0, hpy1))
        dg2y0, dg2y1 = iv_sub(dg2y0, dg2y1, dSy0, dSy1)
        dg2y0, dg2y1 = iv_add(dg2y0, dg2y1, wx0, wx1)
        dg2y0, dg2y1 = iv_sub(dg2y0, dg2y1, *iv_mul(pmx0, pmx1, dwy0, dwy1))

        if mode == "Lfl":
            dg2x0, dg2x1 = iv_add(dg2x0, dg2x1, *iv_scale(0.5 * Lfl_cert, hpx0, hpx1))
            dg2y0, dg2y1 = iv_add(dg2y0, dg2y1, *iv_scale(0.5 * Lfl_cert, hpy0, hpy1))
        elif mode == "cs":
            dg2x0, dg2x1 = iv_add(dg2x0, dg2x1, *iv_scale(0.5 * Lfl_cert, hpx0, hpx1))
            dg2y0, dg2y1 = iv_add(dg2y0, dg2y1, *iv_scale(0.5 * Lfl_cert, hpy0, hpy1))
            if g[a] >= t0 - 1e-12:
                dpsx0, dpsx1 = iv_add(hx0, hx1, *iv_mul(np.maximum(0.0, rd_lo(x0 - t0)), np.maximum(0.0, rd_hi(x1 - t0)), hpx0, hpx1))
                dg2x0, dg2x1 = iv_sub(dg2x0, dg2x1, *iv_scale(0.5 * z_cert, dpsx0, dpsx1))
            if g[b] >= t0 - 1e-12:
                dpsy0, dpsy1 = iv_add(hy0, hy1, *iv_mul(np.maximum(0.0, rd_lo(y0 - t0)), np.maximum(0.0, rd_hi(y1 - t0)), hpy0, hpy1))
                dg2y0, dg2y1 = iv_sub(dg2y0, dg2y1, *iv_scale(0.5 * z_cert, dpsy0, dpsy1))
        elif mode == "gt":
            dg2x0, dg2x1 = iv_sub(dg2x0, dg2x1, *iv_scale(0.5 * z_cert, hpx0, hpx1))
            dg2x0, dg2x1 = iv_add(dg2x0, dg2x1, *iv_mul(hpx0, hpx1, vy0, vy1))
            dg2x0, dg2x1 = iv_sub(dg2x0, dg2x1, *iv_mul(dmy0, dmy1, dvx0, dvx1))
            dg2y0, dg2y1 = iv_sub(dg2y0, dg2y1, *iv_scale(0.5 * z_cert, hpy0, hpy1))
            dg2y0, dg2y1 = iv_add(dg2y0, dg2y1, *iv_mul(hpy0, hpy1, vx0, vx1))
            dg2y0, dg2y1 = iv_sub(dg2y0, dg2y1, *iv_mul(dmx0, dmx1, dvy0, dvy1))
        elif mode == "chi":
            c_h = 0.5 * (Lfl_cert - z_cert)
            ch0, ch1 = s_lo(c_h, 4), s_hi(c_h, 4)
            dg2x0, dg2x1 = iv_add(dg2x0, dg2x1, *iv_mul(np.full_like(x0, ch0), np.full_like(x0, ch1), hpx0, hpx1))
            dg2x0, dg2x1 = iv_sub(dg2x0, dg2x1, *iv_mul(hpx0, hpx1, vy0, vy1))
            dg2x0, dg2x1 = iv_sub(dg2x0, dg2x1, *iv_mul(hymH0, hymH1, dvx0, dvx1))
            dg2y0, dg2y1 = iv_add(dg2y0, dg2y1, *iv_mul(np.full_like(x0, ch0), np.full_like(x0, ch1), hpy0, hpy1))
            dg2y0, dg2y1 = iv_sub(dg2y0, dg2y1, *iv_mul(hpy0, hpy1, vx0, vx1))
            dg2y0, dg2y1 = iv_sub(dg2y0, dg2y1, *iv_mul(hxmH0, hxmH1, dvy0, dvy1))

        return g1_0, g2_0, dg1x0, dg1x1, dg1y0, dg1y1, dg2x0, dg2x1, dg2y0, dg2y1

    int_g1_min = 1e9; int_g2_min = 1e9; int_boxes = 0
    for a in range(1, K - 2):
        assert (g[a + 1] <= t0 + 1e-12) or (g[a] >= t0 - 1e-12), f"t0={t0} splits cell {a}!"
        for b in range(a, K - 2):
            x0 = np.array([g[a]], dtype=np.float64); x1 = np.array([g[a + 1]], dtype=np.float64)
            y0 = np.array([g[b]], dtype=np.float64); y1 = np.array([g[b + 1]], dtype=np.float64)
            for depth in range(20):
                if len(x0) == 0: break
                if a == b:
                    keep = x0 < y1
                    x0, x1, y0, y1 = x0[keep], x1[keep], y0[keep], y1[keep]
                    if len(x0) == 0: break

                g1_raw, g2_raw, dg1x0, dg1x1, dg1y0, dg1y1, dg2x0, dg2x1, dg2y0, dg2y1 = eval_val_and_grad(x0, x1, y0, y1, a, b, True)
                xc = 0.5 * (x0 + x1); yc = 0.5 * (y0 + y1)
                rx = rd_hi(np.maximum(rd_hi(x1 - xc), rd_hi(xc - x0)))
                ry = rd_hi(np.maximum(rd_hi(y1 - yc), rd_hi(yc - y0)))
                g1_c, g2_c = eval_val_and_grad(xc, xc, yc, yc, a, b, False)

                mag_g1x = np.maximum(np.abs(dg1x0), np.abs(dg1x1))
                mag_g1y = np.maximum(np.abs(dg1y0), np.abs(dg1y1))
                g1_cf = rd_lo(g1_c - rd_hi(rd_hi(rx * mag_g1x) + rd_hi(ry * mag_g1y)), 4)

                mag_g2x = np.maximum(np.abs(dg2x0), np.abs(dg2x1))
                mag_g2y = np.maximum(np.abs(dg2y0), np.abs(dg2y1))
                g2_cf = rd_lo(g2_c - rd_hi(rd_hi(rx * mag_g2x) + rd_hi(ry * mag_g2y)), 4)

                if a == b:
                    is_diag = (x0 == y0) & (x1 == y1)
                    if np.any(is_diag):
                        r_d = np.maximum(rx, ry)
                        s1_0, s1_1 = iv_add(dg1x0, dg1x1, dg1y0, dg1y1)
                        d1_0, _ = iv_sub(dg1y0, dg1y1, dg1x0, dg1x1)
                        g1_tri = rd_lo(g1_c - rd_hi(r_d * np.maximum(np.abs(s1_0), np.abs(s1_1)))
                                       + rd_lo(r_d * np.minimum(0.0, d1_0)), 4)
                        g1_cf = np.where(is_diag, np.maximum(g1_cf, g1_tri), g1_cf)

                        s2_0, s2_1 = iv_add(dg2x0, dg2x1, dg2y0, dg2y1)
                        d2_0, _ = iv_sub(dg2y0, dg2y1, dg2x0, dg2x1)
                        g2_tri = rd_lo(g2_c - rd_hi(r_d * np.maximum(np.abs(s2_0), np.abs(s2_1)))
                                       + rd_lo(r_d * np.minimum(0.0, d2_0)), 4)
                        g2_cf = np.where(is_diag, np.maximum(g2_cf, g2_tri), g2_cf)

                g1_lo = np.maximum(g1_raw, g1_cf)
                g2_lo = np.maximum(g2_raw, g2_cf)
                ok = (g1_lo > 0.0) & (g2_lo > 0.0)
                if np.any(ok):
                    int_g1_min = min(int_g1_min, float(g1_lo[ok].min()))
                    int_g2_min = min(int_g2_min, float(g2_lo[ok].min()))
                    int_boxes += int(np.sum(ok))
                bad = ~ok
                if not np.any(bad):
                    x0 = np.array([]); break
                bx0, bx1, by0, by1 = x0[bad], x1[bad], y0[bad], y1[bad]
                xm = 0.5 * (bx0 + bx1); ym = 0.5 * (by0 + by1)
                x0 = np.concatenate([bx0, xm, bx0, xm])
                x1 = np.concatenate([xm, bx1, xm, bx1])
                y0 = np.concatenate([by0, by0, ym, ym])
                y1 = np.concatenate([ym, ym, by1, by1])
            assert len(x0) == 0, f"{cert_name}: Interior cell ({a},{b}) [{g[a]},{g[a+1]}]x[{g[b]},{g[b+1]}] UNCERTIFIED ({len(x0)} boxes)!"

    elapsed = time.time() - t_start
    print(f"  [PASS] {cert_name:8s} ({elapsed:5.2f}s) | eigP>={eigP_lo:.2e}, eigS>={eigS_lo:.2e} | "
          f"LC=({lc_g1_min:.2e},{lc_g2_min:.2e}) RC=({rc_g1_min:.2e},{rc_g2_min:.2e}) TL=({tl_g1_min:.2e},{tl_g2_min:.2e}) | "
          f"LS({ls_boxes})=({ls_g1_min:.2e},{ls_g2_min:.2e}) RS({rs_boxes})=({rs_g1_min:.2e},{rs_g2_min:.2e}) | "
          f"INT({int_boxes})=({int_g1_min:.2e},{int_g2_min:.2e})", flush=True)


if __name__ == "__main__":
    t0_all = time.time()
    data = np.load(CERTS)
    p_lim = float(data["p_lim"])
    lam = float(data["lam"])
    th = float(data["th"])
    t0 = float(data["t0"])
    delta = float(data["delta"])
    Hc = float(data["Hc"])
    g = data["g"]
    Lfl_cert = float(data["Lfl_cert"])
    cs_cert = float(data["cs_cert"])
    gt_cert = float(data["gt_cert"])
    chi_cert = float(data["chi_cert"])
    z_zeros = np.zeros_like(g)

    print("==========================================================================================", flush=True)
    print(f"PART 1: 100% IEEE-754 OUTWARD-ROUNDED CONTINUUM [0, 1]^2 VERIFIER (p_lim = {p_lim:.6f})", flush=True)
    print(f"  lam={lam}, th={th}, t0={t0}, delta={delta}, Hc={Hc}, K={len(g)}", flush=True)
    print(f"  Lfl <= {Lfl_cert:.8f}, cs >= {cs_cert:.7f}, gt >= {gt_cert:.7f}, chi84 >= {chi_cert:.7f}", flush=True)
    print("==========================================================================================", flush=True)

    verify_certificate("L_fl",  "Lfl", Lfl_cert, Lfl_cert, delta, Hc, p_lim, lam, th, t0, g,
                       data["Lfl_P"], data["Lfl_S"], data["Lfl_phi"], data["Lfl_w"], z_zeros)
    verify_certificate("c_s",   "cs",  cs_cert,  Lfl_cert, delta, Hc, p_lim, lam, th, t0, g,
                       data["cs_P"],  data["cs_S"],  data["cs_phi"],  data["cs_w"],  z_zeros)
    verify_certificate("g_t",   "gt",  gt_cert,  Lfl_cert, delta, Hc, p_lim, lam, th, t0, g,
                       data["gt_P"],  data["gt_S"],  data["gt_phi"],  data["gt_w"],  data["gt_v"])
    verify_certificate("chi84", "chi", chi_cert, Lfl_cert, delta, Hc, p_lim, lam, th, t0, g,
                       data["chi_P"], data["chi_S"], data["chi_phi"], data["chi_w"], data["chi_v"])

    print("==========================================================================================", flush=True)
    print(f"ALL 4 CONTINUUM [0, 1]^2 CERTIFICATES 100% CERTIFIED IN {time.time() - t0_all:.2f}s!", flush=True)
    print("==========================================================================================", flush=True)
