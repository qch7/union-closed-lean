import math, numpy as np
import torch

def h_bin(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)

print("=== 1. Exact threshold of (1-lam)*delta_0 + lam*Bern(q)^n with q >= 1/2 ===")
qs = np.linspace(0.5, 0.999, 5000)
vals = []
for q in qs:
    hq = h_bin(q)
    h2 = h_bin(2*q - q*q)
    lam = hq / (2*hq - h2)
    p = lam * q
    vals.append((p, q, lam))
best_p, best_q, best_lam = min(vals)
print(f"min p over q in [0.5, 1]: p = {best_p:.8f} at q = {best_q:.6f}, lam = {best_lam:.6f}")

# WAIT: What about q < 0.5 in (1-lam)*delta_0 + lam*Bern(q)^n?!
# On (1-lam)*delta_0 + lam*Bern(q)^n for n -> inf:
#   For ANY alpha > 0 (fixed): C^(alpha) has:
#     (1-lam) mass at 0
#     lam mass at Bern(q + (1-alpha)*q*(1-q))^n
#   So H(C^(alpha))/n - H(A)/n = lam * [ h(q + (1-alpha)*q*(1-q)) - h(q) ]!
#   When q < 0.5, choosing alpha close to 1 gives q + (1-alpha)*q*(1-q) in (q, 0.5), so h(...) > h(q) STRICTLY!!
#   WAIT A SECOND!! WHAT ABOUT A 2-COMPONENT MIXTURE w1*Bern(q1)^n + w2*Bern(q2)^n with q1 < 0.5 < q2?!
#   LET'S CHECK!!
#   Suppose mu = w0*delta_0 + w1*Bern(q1)^n + w2*Bern(q2)^n (n -> inf, all q_k distinct)!
#   For ANY fixed alpha in (0, 1):
#     Given A from component k, A_S identifies component k with prob 1 - 2^{-Omega(n)}!
#     So B ALSO comes from component k!
#     Thus H(C^(alpha))/n - H(A)/n = sum_k w_k * [ h(q_k + (1-alpha)q_k(1-q_k)) - h(q_k) ]!!
#   At alpha = 0 (independent A, B):
#     H(C^(0))/n - H(A)/n = sum_{j,k} w_j w_k h(q_j + q_k - q_j q_k) - sum_k w_k h(q_k)!!
#   HOLD EVERYTHING!! LET'S OPTIMIZE OVER GENERAL K-BERNOULLI MIXTURES (w_k, q_k) RIGHT NOW!!

print("\n=== 2. Testing K-Bernoulli mixtures (asymptotic n -> inf) for max_alpha [H(C^(alpha)) - H(A)] <= 0 ===")
from scipy.optimize import minimize

def test_bernoulli_mixture(K, n_trials=40):
    alphas = np.concatenate([[0.0], np.linspace(0.05, 0.99, 30), [0.999]])
    best_p = 1.0
    best_cfg = None
    rng = np.random.default_rng(42 + K)
    # Use PyTorch for fast exact optimization!
    # Parameters: logits w (R, K), logits q (R, K)
    R = 120
    torch.manual_seed(100 + K)
    w_log = torch.randn((R, K), dtype=torch.float64, requires_grad=True)
    q_log = torch.randn((R, K), dtype=torch.float64, requires_grad=True)
    alphas_t = torch.tensor(alphas, dtype=torch.float64) # (A,)
    opt = torch.optim.Adam([w_log, q_log], lr=0.05)

    def h_t(x):
        xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
        return -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc)

    # First minimize p_marg subject to max_alpha gain <= 0
    for step in range(1200):
        opt.zero_grad()
        w = torch.softmax(w_log, dim=1) # (R, K)
        q = torch.sigmoid(q_log)        # (R, K)
        # Allow one component to be near 0 (delta_0) naturally via sigmoid
        HA = torch.sum(w * h_t(q), dim=1) # (R,)
        # alpha = 0:
        q_or = q[:, :, None] + q[:, None, :] - q[:, :, None] * q[:, None, :] # (R, K, K)
        H0 = torch.sum(w[:, :, None] * w[:, None, :] * h_t(q_or), dim=(1, 2)) # (R,)
        g0 = (H0 - HA)[:, None] # (R, 1)
        # alpha > 0:
        a_pos = alphas_t[1:] # (A-1,)
        q_a = q[:, :, None] + (1.0 - a_pos[None, None, :]) * q[:, :, None] * (1.0 - q[:, :, None]) # (R, K, A-1)
        Ha = torch.sum(w[:, :, None] * h_t(q_a), dim=1) # (R, A-1)
        ga = Ha - HA[:, None]
        gains = torch.cat([g0, ga], dim=1) # (R, A)
        # Also include exact alpha -> 1^- derivative: sum_k w_k q_k (1-q_k) log2((1-q_k)/q_k)
        q_c = torch.clamp(q, 1e-12, 1.0 - 1e-12)
        deriv1 = torch.sum(w * q_c * (1.0 - q_c) * torch.log2((1.0 - q_c) / q_c), dim=1, keepdim=True)
        all_g = torch.cat([gains, deriv1], dim=1)
        max_g = torch.max(all_g, dim=1).values
        p_marg = torch.sum(w * q, dim=1)
        pen = (200.0 if step < 600 else 2000.0) * torch.relu(max_g + 1e-6) ** 2
        pen_H = 50.0 * torch.relu(0.05 - HA) ** 2
        loss = torch.sum(p_marg + pen + pen_H)
        loss.backward()
        opt.step()

    with torch.no_grad():
        w = torch.softmax(w_log, dim=1)
        q = torch.sigmoid(q_log)
        HA = torch.sum(w * h_t(q), dim=1)
        q_or = q[:, :, None] + q[:, None, :] - q[:, :, None] * q[:, None, :]
        H0 = torch.sum(w[:, :, None] * w[:, None, :] * h_t(q_or), dim=(1, 2))
        g0 = (H0 - HA)[:, None]
        a_pos = alphas_t[1:]
        q_a = q[:, :, None] + (1.0 - a_pos[None, None, :]) * q[:, :, None] * (1.0 - q[:, :, None])
        Ha = torch.sum(w[:, :, None] * h_t(q_a), dim=1)
        ga = Ha - HA[:, None]
        q_c = torch.clamp(q, 1e-12, 1.0 - 1e-12)
        deriv1 = torch.sum(w * q_c * (1.0 - q_c) * torch.log2((1.0 - q_c) / q_c), dim=1, keepdim=True)
        all_g = torch.cat([g0, ga, deriv1], dim=1)
        max_g = torch.max(all_g, dim=1).values
        p_marg = torch.sum(w * q, dim=1)
        valid = (max_g <= 1e-5) & (HA > 0.05)
        if torch.any(valid):
            p_v = torch.where(valid, p_marg, torch.full_like(p_marg, 9.0))
            idx = torch.argmin(p_v).item()
            print(f"  K={K}: min p_marg = {p_marg[idx].item():.8f}  (max_g={max_g[idx].item():+.2e}, g0={g0[idx,0].item():+.5f}, deriv1={deriv1[idx,0].item():+.5f}, HA={HA[idx].item():.4f})")
            ws = w[idx].numpy()
            qs_v = q[idx].numpy()
            order = np.argsort(qs_v)
            pairs = [(round(float(ws[i]), 5), round(float(qs_v[i]), 5)) for i in order if ws[i] > 1e-4]
            print(f"       (w, q) = {pairs}")
        else:
            print(f"  K={K}: no valid mixture found!")

for K in [2, 3, 4, 6]:
    test_bernoulli_mixture(K)
