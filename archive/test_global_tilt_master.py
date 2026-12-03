import math
import numpy as np
import torch

def h_bin(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)

def h_bin_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc)

# ==============================================================================
# MASTER INEQUALITY TEST FOR GLOBAL EXPONENTIAL TILT mu_{-beta}(x) ~ mu0(x) * 2^{-beta |x|}
#
# For ANY union-closed family F with mu0 = Unif(F), and ANY beta >= 0 (or beta in R):
#   A, B ~ i.i.d. mu_{-beta}  ==>  A u B in F
#   ==> H(A u B) <= log2 |F| = H(mu_{-beta}) + D_KL(mu_{-beta} || mu0)
#   ==> Delta_tilt(mu0; beta) := H(A_{-beta} u B_{-beta}) - H(mu_{-beta}) - D_KL(mu_{-beta} || mu0) <= 0 !
#
# IMPORTANT NOTE:
#   For general (possibly non-uniform!) mu0, H(nu) + D_KL(nu || mu0) = E_nu[-log2 mu0(X)] (cross-entropy!).
#   When mu0 = Unif(F), E_nu[-log2 mu0(X)] = log2 |F| = H(mu0) EXACTLY!
#   Wait: let's check BOTH:
#     (I)  Cross-entropy form (valid for ALL UC families, and testable on arbitrary mu0!):
#          G_cross(mu0; beta) := H_lb^ind(mu_{-beta}) - E_{mu_{-beta}}[-log2 mu0(X)]
#     (II) Exact Uniform-support form (for true flat/uniform subsets S subset {0,1}^n!):
#          G_flat(S; beta)    := H(A_{-beta} u B_{-beta}) - log2 |S|
#     (III) Jensen-relaxed form (ONLY uses E_{mu0}[|A|] <= c*n, NO D_KL needed!):
#          G_jensen(mu0; beta):= H_lb^ind(mu_{-beta}) - H(mu_{-beta}) - beta*(E_{mu0}[|A|] - E_{mu_{-beta}}[|A|])
#
# Notice: G_jensen <= G_cross ALWAYS (since D_KL(mu_{-beta}||mu0) <= beta*(E_0 - E_{-beta})?
# WAIT! CHECK THAT SIGN!!
#   D_KL(mu_{-beta} || mu0) = -beta E_{-beta} - log2 E_0[2^{-beta|A|}]
#   Since E_0[2^{-beta|A|}] >= 2^{-beta E_0}, we have -log2 E_0[2^{-beta|A|}] <= beta E_0!
#   YES!! D_KL(mu_{-beta} || mu0) <= beta*(E_0[|A|] - E_{-beta}[|A|]) ALWAYS!!
#   SO G_jensen(mu0; beta) <= G_cross(mu0; beta) ALWAYS!!
#   AND FOR ANY TRUE UNION-CLOSED FAMILY F (mu0 = Unif(F)):
#     G_jensen(mu0; beta) <= G_cross(mu0; beta) = H_lb^ind(mu_{-beta}) - log2 |F| <= H(A_{-beta} u B_{-beta}) - log2 |F| <= 0 !!
# ==============================================================================

print("=== TEST 1: Single-bit Bern(p) under G_cross AND G_jensen! ===", flush=True)
betas = np.linspace(0.0, 2.5, 251)
for p in [0.382, 0.40, 0.42, 0.45, 0.48, 0.49, 0.499]:
    best_cross = -1e9; bc = 0.0
    best_jens  = -1e9; bj = 0.0
    for b in betas:
        q = (p * (2.0 ** (-b))) / (1.0 - p + p * (2.0 ** (-b)))
        hz = h_bin(2*q - q*q)
        hq = h_bin(q)
        h_cross = -q * math.log2(p) - (1.0 - q) * math.log2(1.0 - p)
        g_c = hz - h_cross
        g_j = hz - hq - b * (p - q)
        if g_c > best_cross: best_cross, bc = g_c, b
        if g_j > best_jens:  best_jens,  bj = g_j, b
    print(f"  p={p:.3f}: max_b G_cross={best_cross:+.6f} (at b={bc:.2f}) | max_b G_jensen={best_jens:+.6f} (at b={bj:.2f})", flush=True)

print("\n=== TEST 2: Asymptotic K-component Product Mixtures sum_j w_j prod_m Bern(q_{j,m})^{alpha_m * M} ===", flush=True)
# A K-component mixture on B blocks of relative lengths alpha_1, ..., alpha_B (sum alpha_m = 1).
# Component j (weight w_j) has Bern(q_{j,m}) on block m.
# Under global tilt beta >= 0:
#   Effective log2 weight per M of component j is:
#     psi_j(beta) = sum_m alpha_m * log2(1 - q_{j,m} + q_{j,m} * 2^{-beta}) !
#   Wait: as M -> inf, mu_{-beta} concentrates ENTIRELY on argmax_j psi_j(beta)!!
#   WAIT A SECOND!! Let's check BOTH finite M AND M -> inf!!
#   At M -> inf: let J* = argmax_j psi_j(beta).
#   For ANY fixed beta > 0, if psi_j(beta) has a UNIQUE maximum j*, then mu_{-beta} puts 100% mass on comp j* (tilted to q'_{j*,m})!
#   What is (1/M) * D_KL(mu_{-beta} || mu0) as M -> inf?!
#     (1/M) log2 E_{mu0}[2^{-beta|A|}] -> max_j psi_j(beta) = psi_{j*}(beta) !!
#     So (1/M) D_KL(mu_{-beta} || mu0) -> -psi_{j*}(beta) - beta * E_{j*,beta}[|A|/M]
#                                      = sum_m alpha_m * D_KL(q'_{j*,m} || q_{j*,m}) !!
#   AND WHAT IF TWO COMPONENTS TIE (psi_1(beta) == psi_2(beta))?!
#   Let's test BOTH finite-n unconstrained distributions AND K-component B-block mixtures with PyTorch!

def eval_nbit_tilt(mu0, n, betas_t):
    """
    mu0: (R, 2^n) arbitrary probability distribution on {0,1}^n.
    Computes EXACT:
      - G_exact_union(beta) = H(A_{-beta} u B_{-beta}) - E_{mu_{-beta}}[-log2 mu0(X)]
      - G_lb_cross(beta)    = H_lb^ind(mu_{-beta}) - E_{mu_{-beta}}[-log2 mu0(X)]
      - G_lb_jensen(beta)   = H_lb^ind(mu_{-beta}) - H(mu_{-beta}) - beta*(E_0[|A|] - E_{-beta}[|A|])
    for EVERY beta in betas_t!
    """
    R, N = mu0.shape
    # Hamming weights of 0..N-1
    idx_arr = torch.arange(N, dtype=torch.long)
    hw = torch.zeros(N, dtype=torch.float64)
    for k in range(n):
        hw += ((idx_arr >> k) & 1).to(torch.float64)
    # Marginals of mu0
    mu0_bits = mu0.view(R, *([2]*n))
    p_list = []
    for k in range(n):
        dims = [d for d in range(1, n+1) if d != k+1]
        p_k = mu0_bits.sum(dim=dims)[:, 1] if dims else mu0_bits[:, 1]
        p_list.append(p_k)
    max_p = torch.max(torch.stack(p_list, dim=1), dim=1).values
    E0 = torch.sum(mu0 * hw[None, :], dim=1)
    mu0_c = torch.clamp(mu0, min=1e-15)
    H0 = -torch.sum(mu0 * torch.log2(mu0_c), dim=1)

    # Precompute bitwise OR table for exact H(A u B)
    or_idx = (idx_arr[:, None] | idx_arr[None, :])  # (N, N)

    best_exact = torch.full((R,), -1e9, dtype=torch.float64)
    best_lbc   = torch.full((R,), -1e9, dtype=torch.float64)
    best_lbj   = torch.full((R,), -1e9, dtype=torch.float64)

    for beta in betas_t:
        w = mu0 * torch.pow(2.0, -beta * hw[None, :])
        Z = torch.sum(w, dim=1, keepdim=True)
        nu = w / torch.clamp(Z, min=1e-30)
        nu_c = torch.clamp(nu, min=1e-15)
        H_nu = -torch.sum(nu * torch.log2(nu_c), dim=1)
        H_cross = -torch.sum(nu * torch.log2(mu0_c), dim=1)
        E_nu = torch.sum(nu * hw[None, :], dim=1)

        # Exact H(A_nu u B_nu)
        P_ab = nu[:, :, None] * nu[:, None, :]  # (R, N, N)
        # Scatter-add into union distribution
        P_u = torch.zeros((R, N), dtype=torch.float64)
        P_u.scatter_add_(1, or_idx.view(1, N*N).expand(R, N*N), P_ab.view(R, N*N))
        H_u = -torch.sum(P_u * torch.log2(torch.clamp(P_u, min=1e-15)), dim=1)

        # Chain-rule H_lb^ind(nu)
        P_ind = torch.ones((R, 1, 1), dtype=torch.float64)
        H_lb = torch.zeros(R, dtype=torch.float64)
        for k in range(n):
            K = 1 << k
            rem = N // (2 * K)
            nu_k1 = nu.view(R, 2 * K, rem).sum(dim=2).view(R, K, 2)
            nu_k = nu_k1.sum(dim=2)
            denom = torch.where(nu_k > 1e-15, nu_k, torch.ones_like(nu_k))
            q = nu_k1[:, :, 1] / denom
            x = q[:, :, None].expand(R, K, K)
            y = q[:, None, :].expand(R, K, K)
            H_lb = H_lb + torch.sum(P_ind * h_bin_t(x + y - x * y), dim=(1, 2))
            if k < n - 1:
                Pn = torch.empty((R, K, 2, K, 2), dtype=torch.float64)
                Pn[:, :, 0, :, 0] = P_ind * (1-x) * (1-y)
                Pn[:, :, 0, :, 1] = P_ind * (1-x) * y
                Pn[:, :, 1, :, 0] = P_ind * x * (1-y)
                Pn[:, :, 1, :, 1] = P_ind * x * y
                P_ind = Pn.reshape(R, 2 * K, 2 * K)

        g_ex  = (H_u  - H_cross) / torch.clamp(H0, min=0.02)
        g_lbc = (H_lb - H_cross) / torch.clamp(H0, min=0.02)
        g_lbj = (H_lb - H_nu - beta * (E0 - E_nu)) / torch.clamp(H0, min=0.02)
        best_exact = torch.maximum(best_exact, g_ex)
        best_lbc   = torch.maximum(best_lbc, g_lbc)
        best_lbj   = torch.maximum(best_lbj, g_lbj)

    return best_exact, best_lbc, best_lbj, H0, max_p

print("\n=== TEST 2: Unconstrained general n-bit distributions mu0 on {0,1}^n! ===", flush=True)
betas_scan = [0.0, 0.15, 0.35, 0.60, 0.90, 1.30, 1.80]
for mode in ["G_exact_cross", "G_lb_cross", "G_lb_jensen"]:
    print(f"\n--- Mode: {mode} ---", flush=True)
    for n in [2, 3, 4]:
        N = 1 << n
        R = 100
        steps = 1000
        torch.manual_seed(55000 + n)
        logits = torch.randn((R, N), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([logits], lr=0.06)
        for step in range(steps):
            opt.zero_grad()
            mu0 = torch.softmax(logits, dim=1)
            g_ex, g_lbc, g_lbj, H0, max_p = eval_nbit_tilt(mu0, n, betas_scan)
            obj = g_ex if mode == "G_exact_cross" else (g_lbc if mode == "G_lb_cross" else g_lbj)
            w_pen = 50.0 if step < 330 else (500.0 if step < 660 else 5000.0)
            loss = torch.sum(max_p + w_pen * torch.relu(obj + 1e-4)**2 + 50.0 * torch.relu(0.05 - H0)**2)
            loss.backward()
            opt.step()
        with torch.no_grad():
            mu0 = torch.softmax(logits, dim=1)
            g_ex, g_lbc, g_lbj, H0, max_p = eval_nbit_tilt(mu0, n, betas_scan)
            obj = g_ex if mode == "G_exact_cross" else (g_lbc if mode == "G_lb_cross" else g_lbj)
            valid = (obj <= 1e-4) & (H0 > 0.05)
            if not torch.any(valid):
                print(f"  n={n}: NO counterexample! min obj={obj.min().item():+.5f}", flush=True)
            else:
                mp_v = torch.where(valid, max_p, torch.full_like(max_p, 9.0))
                idx = torch.argmin(mp_v).item()
                print(f"  n={n}: min max_p = {max_p[idx].item():.6f} (H0={H0[idx].item():.4f}, obj={obj[idx].item():+.6f})", flush=True)
                mv = mu0[idx].numpy()
                supp = [(bin(u)[2:].zfill(n), round(float(mv[u]), 4)) for u in range(N) if mv[u] > 1e-2]
                print(f"       top support: {supp[:8]}", flush=True)
