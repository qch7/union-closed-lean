import math
import numpy as np
import torch

torch.set_default_dtype(torch.float64)

def h_t(x):
    x = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(x * torch.log2(x) + (1.0 - x) * torch.log2(1.0 - x))

def eval_chain(P, n, perm, theta=0.10604564474):
    shape = (2,) * n
    Pt = P.reshape(shape).permute(*perm).reshape(-1)
    P_nd = Pt.reshape(shape)
    H_P = -torch.sum(torch.where(Pt > 1e-15, Pt * torch.log2(torch.clamp(Pt, 1e-15, 1.0)), torch.zeros_like(Pt)))
    W_mix = torch.ones((1, 1), dtype=torch.float64)
    sum_ind = torch.tensor(0.0)
    sum_mix = torch.tensor(0.0)
    for i in range(n):
        rem_axes = tuple(range(i + 1, n))
        marg = P_nd.sum(dim=rem_axes) if rem_axes else P_nd
        m2 = marg.reshape(-1, 2)
        w = m2[:, 0] + m2[:, 1]
        x = torch.where(w > 1e-15, m2[:, 1] / torch.clamp(w, 1e-15, 1.0), torch.zeros_like(w))
        s_xy = x[:, None] + x[None, :] - x[:, None] * x[None, :]
        sum_ind = sum_ind + torch.sum((w[:, None] * w[None, :]) * h_t(s_xy))
        r_xy = theta * torch.maximum(x[:, None], x[None, :]) + (1.0 - theta) * s_xy
        sum_mix = sum_mix + torch.sum(W_mix * h_t(r_xy))
        xa, yb = x[:, None], x[None, :]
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
    return H_P, sum_ind, sum_mix, W_mix

def true_union_H(W_joint, n):
    # W_joint: (2^n, 2^n) joint prob of (A, B) in standard bit order 0..n-1
    N = 1 << n
    # Build union map once
    idx = np.arange(N)
    U_idx = (idx[:, None] | idx[None, :]).reshape(-1)
    Q = torch.zeros(N, dtype=torch.float64)
    Q.scatter_add_(0, torch.tensor(U_idx, dtype=torch.long), W_joint.reshape(-1))
    return -torch.sum(torch.where(Q > 1e-15, Q * torch.log2(torch.clamp(Q, 1e-15, 1.0)), torch.zeros_like(Q)))

def marginals_P(P, n):
    P_nd = P.reshape((2,) * n)
    return torch.stack([P_nd.sum(dim=tuple(j for j in range(n) if j != i))[1] for i in range(n)])

def run_test(n, mode, restarts=10, steps=500):
    fwd = list(range(n))
    rev = list(range(n - 1, -1, -1))
    best_p = 1.0
    best_P = None
    torch.manual_seed(7)
    for r in range(restarts):
        logits = torch.randn(1 << n, requires_grad=True)
        opt = torch.optim.Adam([logits], lr=0.08)
        for st in range(steps):
            opt.zero_grad()
            P = torch.softmax(logits, dim=0)
            ps = marginals_P(P, n)
            pmax = torch.max(ps)
            H_f, ind_f, mix_f, W_mix_f = eval_chain(P, n, fwd, theta=0.10604564474)
            if mode == "chain_single":
                viol = torch.relu(ind_f - H_f) + torch.relu(mix_f - H_f)
            elif mode == "chain_dual":
                H_r, ind_r, mix_r, _ = eval_chain(P, n, rev, theta=0.10604564474)
                viol = torch.relu(ind_f - H_f) + torch.relu(mix_f - H_f) + torch.relu(ind_r - H_r) + torch.relu(mix_r - H_r)
            elif mode == "true_indep":
                H_ind_true = true_union_H(P[:, None] * P[None, :], n)
                viol = torch.relu(H_ind_true - H_f)
            elif mode == "true_indep_mix":
                H_ind_true = true_union_H(P[:, None] * P[None, :], n)
                H_mix_true = true_union_H(W_mix_f, n)
                viol = torch.relu(H_ind_true - H_f) + torch.relu(H_mix_true - H_f)
            elif mode == "true_dual_multi":
                H_ind_true = true_union_H(P[:, None] * P[None, :], n)
                H_mix_true = true_union_H(W_mix_f, n)
                _, _, _, W_m2 = eval_chain(P, n, fwd, theta=0.5)
                H_m2_true = true_union_H(W_m2, n)
                viol = torch.relu(H_ind_true - H_f) + torch.relu(H_mix_true - H_f) + torch.relu(H_m2_true - H_f)
            loss = pmax + 50.0 * viol + torch.relu(0.4 - H_f) * 5.0
            loss.backward()
            opt.step()
            if st > 250 and viol.item() < 1e-6 and H_f.item() > 0.4 and pmax.item() < best_p:
                best_p = pmax.item()
                best_P = (H_f.item(), [round(v, 5) for v in ps.detach().tolist()], [round(v, 4) for v in P.detach().tolist()])
    print(f"n={n} mode={mode:16s} | min pmax = {best_p:.6f} | H={best_P[0] if best_P else None} ps={best_P[1] if best_P else None}", flush=True)

for n in [2, 3]:
    print(f"=== n = {n} ===", flush=True)
    for mode in ["true_indep", "chain_single", "chain_dual", "true_indep_mix", "true_dual_multi"]:
        run_test(n, mode, restarts=12, steps=500)
