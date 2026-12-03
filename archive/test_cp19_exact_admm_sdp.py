import time
import numpy as np
import torch

def h_np(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

def K2_np(x, y):
    return h_np(x + y - x*y) - (1.0 - y)*h_np(x) - (1.0 - x)*h_np(y)

c42 = 0.382885259
th42 = 0.10604564474
lam42 = 1.0 / (2.0 * (1.0 - c42))

# 25-point grid covering [0, 1] including all critical points
xs = np.array([0.0, 0.08, 0.16, 0.24, 0.29649, 0.3095, 0.33, 0.35, 0.37,
               c42, 0.395, 0.415, 0.44, 0.48, 0.53, 0.60, 0.68, 0.76, 0.84, 0.91, 0.96, 0.985, 0.996, 1.0])
G = len(xs)
hx = h_np(xs)
X = xs[:, None]; Y = xs[None, :]
mx = np.maximum(X, Y); ux = X + Y - X*Y
F42 = lam42 * K2_np(X, Y) + (1.0 - lam42) * h_np(th42 * mx + (1.0 - th42) * ux)
R25 = h_np(0.25 * mx + 0.75 * ux)
R10 = h_np(th42 * mx + (1.0 - th42) * ux)

# EXACT PRIMAL-DUAL SOLVER via PyTorch smooth dual maximization + primal feasibility check!
# Wait: look how STUPIDLY CLEAN the EXACT DUAL of the single-step SDP is!!
# Primal:
#   min_{mu >= 0, e >= 0, J1 >= 0, J2 >= 0}
#     c_H * (h^T mu) + (1-w2) <F42, J1> + w2 <R2, J2>
#   s.t.
#     1^T mu = 1,  h^T mu = H,  x^T mu <= p_lim
#     e <= h * mu,  1^T e = H_req,  (c42 - x)^T e <= S
#     J1 1 = mu,  [1 mu^T; mu J1] >= 0
#     J2 1 = mu,  [1 mu^T; mu J2] >= 0
#
# NOW WRITE THE EXACT DUAL (ONLY 2 small PSD matrices + 6 scalars!):
#   Dual variables:
#     - M1 = [gam1, -q1^T; -q1, P1] >= 0   (factorized as L1 @ L1.T, L1 in R^{(G+1) x r}!)
#     - phi1 in R^G
#     - (if w2 > 0): M2 = [gam2, -q2^T; -q2, P2] >= 0 (L2 @ L2.T), phi2 in R^G
#     - a_p >= 0 (for x^T mu <= p_lim)
#     - a_H in R (for h^T mu = H)
#     - kap >= 0 (for (c42 - x)^T e <= S)
#     - tau in R (for 1^T e = H_req)
#   Exact constraints:
#     (1) For J1 >= 0:  phi1_i + phi1_j + P1_{ij} <= (1-w2)*F42_{ij}
#         => EXACT shift on phi1: subtract 0.5 * max_{i,j} (phi1_i + phi1_j + P1_{ij} - (1-w2)*F42_{ij})!
#         (Even better: just define psi1_i = phi1_i - shift, AUTOMATICALLY 100% FEASIBLE!!)
#     (2) For J2 >= 0:  phi2_i + phi2_j + P2_{ij} <= w2*R2_{ij}  (same exact shift => 100% FEASIBLE!!)
#     (3) For e_i in [0, h_i mu_i]:
#         dual multiplier u_i >= 0 on (e_i <= h_i mu_i) must satisfy:
#           u_i >= tau - kap*(c42 - x_i)  => optimal u_i = max(0, tau + kap*(x_i - c42))!!
#     (4) For mu_i >= 0, sum mu_i = 1:
#         Dual obj = min_i [ c_H*h_i + 2*(phi1_i + q1_i) + 2*(phi2_i + q2_i) + a_p*x_i + a_H*h_i - u_i*h_i ]
#                    - gam1 - gam2 - a_p*p_lim - a_H*H + tau*H_req - kap*S!!
#
# WHOA!! EVERY SINGLE EVALUATION OF THAT DUAL FORMULA IS A **100% RIGOROUS VALID LOWER BOUND**
# ON THE TRUE SDP OPTIMUM (EVEN BEFORE CONVERGENCE)!! ZERO SELF-DECEPTION POSSIBLE!!

xs_t = torch.tensor(xs, dtype=torch.float64)
hx_t = torch.tensor(hx, dtype=torch.float64)
F42_t = torch.tensor(F42, dtype=torch.float64)
R25_t = torch.tensor(R25, dtype=torch.float64)

def solve_exact_dual(p_lim, H_target, H_req, S, w2=0.0, R2_t=R25_t, rank=6, steps=600):
    use_J2 = (w2 > 1e-12)
    C1 = (1.0 - w2) * F42_t
    C2 = w2 * R2_t
    c_H = (1.0 - w2) * (2.0 * lam42 * (1.0 - p_lim) - 1.0) - w2

    torch.manual_seed(0)
    L1 = (0.05 * torch.randn(G + 1, rank, dtype=torch.float64)).requires_grad_(True)
    phi1 = torch.zeros(G, dtype=torch.float64, requires_grad=True)
    params = [L1, phi1]
    if use_J2:
        L2 = (0.05 * torch.randn(G + 1, rank, dtype=torch.float64)).requires_grad_(True)
        phi2 = torch.zeros(G, dtype=torch.float64, requires_grad=True)
        params += [L2, phi2]
    log_ap = torch.tensor(-2.0, dtype=torch.float64, requires_grad=True)
    a_H = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    log_kap = torch.tensor(-2.0, dtype=torch.float64, requires_grad=True)
    tau = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    params += [log_ap, a_H, log_kap, tau]

    def dual_exact_val(smooth_beta=None):
        M1 = L1 @ L1.T
        gam1 = M1[0, 0]; q1 = -M1[0, 1:]; P1 = M1[1:, 1:]
        # Enforce P1_{ij} + phi1_i + phi1_j <= C1_{ij} strictly by exact shift!
        viol1 = P1 + phi1[:, None] + phi1[None, :] - C1
        if smooth_beta is None:
            s1 = 0.5 * torch.max(viol1)
        else:
            s1 = 0.5 * (torch.logsumexp(smooth_beta * viol1.reshape(-1), dim=0) / smooth_beta)
        phi1_f = phi1 - s1

        if use_J2:
            M2 = L2 @ L2.T
            gam2 = M2[0, 0]; q2 = -M2[0, 1:]; P2 = M2[1:, 1:]
            viol2 = P2 + phi2[:, None] + phi2[None, :] - C2
            if smooth_beta is None:
                s2 = 0.5 * torch.max(viol2)
            else:
                s2 = 0.5 * (torch.logsumexp(smooth_beta * viol2.reshape(-1), dim=0) / smooth_beta)
            phi2_f = phi2 - s2
        else:
            gam2 = 0.0; q2 = 0.0; phi2_f = 0.0

        ap = torch.nn.functional.softplus(log_ap)
        kap = torch.nn.functional.softplus(log_kap)
        if smooth_beta is None:
            u = torch.clamp(tau + kap * (xs_t - c42), min=0.0)
        else:
            u = torch.nn.functional.softplus(smooth_beta * (tau + kap * (xs_t - c42))) / smooth_beta

        aH_val = a_H if H_target is not None else 0.0
        lin_mu = c_H * hx_t + 2.0 * (phi1_f + q1) + 2.0 * (phi2_f + q2) + ap * xs_t + aH_val * hx_t - u * hx_t
        if smooth_beta is None:
            m_min = torch.min(lin_mu)
        else:
            m_min = -torch.logsumexp(-smooth_beta * lin_mu, dim=0) / smooth_beta

        H_term = aH_val * H_target if H_target is not None else 0.0
        return m_min - gam1 - gam2 - ap * p_lim - H_term + tau * H_req - kap * S

    opt = torch.optim.Adam(params, lr=0.05)
    best_exact = -1e9
    for st in range(steps):
        beta = 200.0 if st < 200 else (1500.0 if st < 400 else 8000.0)
        if st == 200:
            for g in opt.param_groups: g['lr'] = 0.015
        elif st == 400:
            for g in opt.param_groups: g['lr'] = 0.003
        opt.zero_grad()
        loss = -dual_exact_val(smooth_beta=beta)
        loss.backward()
        opt.step()
        if st % 50 == 49:
            with torch.no_grad():
                v = float(dual_exact_val(smooth_beta=None))
                if v > best_exact: best_exact = v
    with torch.no_grad():
        v = float(dual_exact_val(smooth_beta=None))
        if v > best_exact: best_exact = v
    return best_exact

t0 = time.time()
p_test = 0.38340
print(f"=== 100%-VALID RIGOROUS DUAL LOWER BOUNDS ON 24-POINT GRID AT p = {p_test} ===", flush=True)
for w2 in [0.0, 0.03, 0.08]:
    print(f"\n--- p = {p_test}, w2 = {w2:.2f} (R2 = mix(0.25)) ---", flush=True)
    for Ht, alpha, S in [(0.77, 0.0, 0.0), (0.77, 0.2, 0.0), (0.77, 0.3, 0.0),
                         (0.77, 0.4, 0.0), (0.77, 0.5, 0.0), (0.77, 0.7, 0.0),
                         (0.77, 0.5, 0.015), (0.77, 0.5, 0.025),
                         (0.50, 0.5, 0.015), (0.50, 0.7, 0.015)]:
        v = solve_exact_dual(p_test, Ht, alpha*Ht, S, w2=w2, steps=600)
        print(f"  H={Ht:.2f}, a={alpha:.1f}, S={S:.3f}: RIGOROUS DUAL >= {v:+.6f}", flush=True)
print(f"\nTotal time: {time.time() - t0:.2f}s", flush=True)
