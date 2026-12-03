import math
import numpy as np
import torch

torch.set_default_dtype(torch.float64)

def h_t(x):
    x = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(x * torch.log2(x) + (1.0 - x) * torch.log2(1.0 - x))

# ==============================================================================
# EXACT PyTorch Differentiable Evaluator for n-bit distribution P on {0,1}^n:
# Computes for ANY permutation perm:
#   - H(P)
#   - E_{ind}[sum_i h(X_i + Y_i - X_i Y_i)]      (chain-rule indep 2-copy)
#   - E_{mix(th)}[sum_i h(r_th(X_i, Y_i))]        (chain-rule mix(th) 2-copy)
#   - True H(A U B) for indep and mix(th)         (full joint, no chain-rule drop!)
#   - Marginals p_1, ..., p_n
# ==============================================================================
def eval_chain_bounds(P, n, perm, theta=0.10604564474):
    # P: tensor of shape (2^n,), non-negative, sum=1
    # Reorder axes of P to follow perm!
    shape = (2,) * n
    Pt = P.reshape(shape).permute(*perm).reshape(-1)
    # Marginals of Pt along its coordinates 0..n-1:
    P_nd = Pt.reshape(shape)
    H_P = -torch.sum(torch.where(Pt > 1e-15, Pt * torch.log2(torch.clamp(Pt, 1e-15, 1.0)), torch.zeros_like(Pt)))

    # Chain rule along axes 0..n-1:
    # At step i, prefix a in {0,1}^i has weight w(a) = sum_{suf} P_nd[a, :]
    # and conditional prob x(a) = P(bit i = 1 | prefix a)
    # Track exact joint distribution W_mix of prefix pairs (a, b) in {0,1}^i x {0,1}^i under mix(theta)!
    W_mix = torch.ones((1, 1), dtype=torch.float64)
    sum_ind = torch.tensor(0.0)
    sum_mix = torch.tensor(0.0)
    sum_2_1mp_H = torch.tensor(0.0)
    sum_J_K2 = torch.tensor(0.0)
    for i in range(n):
        # Marginalize remaining axes i+1..n-1
        rem_axes = tuple(range(i + 1, n))
        if rem_axes:
            marg = P_nd.sum(dim=rem_axes) # shape (2,)*i + (2,)
        else:
            marg = P_nd
        m2 = marg.reshape(-1, 2) # shape (2^i, 2): col 0 is P(a,0), col 1 is P(a,1)
        w = m2[:, 0] + m2[:, 1]
        x = torch.where(w > 1e-15, m2[:, 1] / torch.clamp(w, 1e-15, 1.0), torch.zeros_like(w))
        # Independent 2-copy:
        s_xy = x[:, None] + x[None, :] - x[:, None] * x[None, :]
        W_ind = w[:, None] * w[None, :]
        sum_ind = sum_ind + torch.sum(W_ind * h_t(s_xy))
        p_i = torch.sum(w * x)
        H_i = torch.sum(w * h_t(x))
        sum_2_1mp_H = sum_2_1mp_H + 2.0 * (1.0 - p_i) * H_i

        # mix(theta) 2-copy:
        r_xy = theta * torch.maximum(x[:, None], x[None, :]) + (1.0 - theta) * s_xy
        K2_xy = h_t(s_xy) - (1.0 - x[None, :]) * h_t(x[:, None]) - (1.0 - x[:, None]) * h_t(x[None, :])
        sum_mix = sum_mix + torch.sum(W_mix * h_t(r_xy))
        sum_J_K2 = sum_J_K2 + torch.sum(W_mix * K2_xy)

        # Update W_mix to shape (2^{i+1}, 2^{i+1}):
        # For each pair (a, b), transition probs to (a0,b0), (a0,b1), (a1,b0), (a1,b1)
        xa = x[:, None]
        yb = x[None, :]
        p00 = theta * torch.minimum(1.0 - xa, 1.0 - yb) + (1.0 - theta) * (1.0 - xa) * (1.0 - yb)
        p11 = theta * torch.minimum(xa, yb)             + (1.0 - theta) * xa * yb
        p10 = theta * torch.clamp(xa - yb, min=0.0)     + (1.0 - theta) * xa * (1.0 - yb)
        p01 = theta * torch.clamp(yb - xa, min=0.0)     + (1.0 - theta) * (1.0 - xa) * yb
        M = W_mix.shape[0]
        W_next = torch.zeros((M, 2, M, 2), dtype=torch.float64)
        W_next[:, 0, :, 0] = W_mix * p00
        W_next[:, 0, :, 1] = W_mix * p01
        W_next[:, 1, :, 0] = W_mix * p10
        W_next[:, 1, :, 1] = W_mix * p11
        W_mix = W_next.reshape(2 * M, 2 * M)

    S_var = sum_ind - sum_2_1mp_H - sum_J_K2
    return H_P, sum_ind, sum_mix, S_var

def marginals_P(P, n):
    P_nd = P.reshape((2,) * n)
    ps = []
    for i in range(n):
        axes = tuple(j for j in range(n) if j != i)
        ps.append(P_nd.sum(dim=axes)[1])
    return torch.stack(ps)

# ==============================================================================
# EXPERIMENT 1: Adversarial minimization of max_i p_i on n=2, 3, 4 bits subject to:
#   (a) Single-perm: sum_ind(fwd) <= H(P) AND sum_mix(fwd) <= H(P)
#   (b) Dual-perm:   same for BOTH fwd AND rev!
#   (c) Multi-theta (th=0.0238, 0.106, 0.5) + Dual-perm!
# ==============================================================================
def run_adv(n, mode="single", n_restarts=12, steps=600):
    fwd = list(range(n))
    rev = list(range(n - 1, -1, -1))
    best_p = 1.0
    best_info = None
    torch.manual_seed(42)
    for r in range(n_restarts):
        logits = torch.randn(1 << n, requires_grad=True)
        opt = torch.optim.Adam([logits], lr=0.08)
        for st in range(steps):
            opt.zero_grad()
            P = torch.softmax(logits, dim=0)
            ps = marginals_P(P, n)
            pmax = torch.max(ps)
            H_f, ind_f, mix_f, sv_f = eval_chain_bounds(P, n, fwd, theta=0.10604564474)
            viol = torch.relu(ind_f - H_f) + torch.relu(mix_f - H_f)
            if mode in ("dual", "dual_multi"):
                H_r, ind_r, mix_r, sv_r = eval_chain_bounds(P, n, rev, theta=0.10604564474)
                viol = viol + torch.relu(ind_r - H_r) + torch.relu(mix_r - H_r)
            if mode == "dual_multi":
                for th in [0.02381, 0.3, 0.6]:
                    _, _, m1, _ = eval_chain_bounds(P, n, fwd, theta=th)
                    _, _, m2, _ = eval_chain_bounds(P, n, rev, theta=th)
                    viol = viol + torch.relu(m1 - H_f) + torch.relu(m2 - H_r)
            # Prevent degenerate H -> 0!
            pen_H = torch.relu(0.3 - H_f) * 5.0
            loss = pmax + 40.0 * viol + pen_H
            loss.backward()
            opt.step()
            if st == steps - 1 or (st > 300 and viol.item() < 1e-6 and H_f.item() > 0.3):
                if viol.item() < 1e-5 and H_f.item() > 0.3 and pmax.item() < best_p:
                    best_p = pmax.item()
                    best_info = (H_f.item(), sv_f.item()/H_f.item(), [round(x, 5) for x in ps.detach().tolist()])
    print(f"  n={n} mode={mode:10s} | min feasible pmax = {best_p:.6f} | info={best_info}")

print("=== EXPERIMENT 1: Chain-rule Indep + mix(theta) Adversarial Floor (n=2, 3, 4) ===")
for n in [2, 3, 4]:
    run_adv(n, "single", n_restarts=10, steps=500)
    run_adv(n, "dual", n_restarts=10, steps=500)
    run_adv(n, "dual_multi", n_restarts=10, steps=500)
