import math, numpy as np
import torch

def h_bin_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc)

def F_gamma_rule(x, y, gamma, base="max_h"):
    z_lo = torch.maximum(x, y)
    z_hi = torch.clamp(x + y, max=1.0)
    z_ind = x + y - x * y
    if base == "max_h":
        z_star = torch.clamp(torch.full_like(x, 0.5), min=z_lo, max=z_hi)
    elif base == "z_clamp":
        z_star = torch.minimum(z_ind, torch.maximum(torch.full_like(x, 0.5), z_lo))
    elif base == "indep":
        z_star = z_ind
    return (1.0 - gamma) * z_lo + gamma * z_star

def eval_tree_F_gamma(mu_leaf, q_leaf, D, gamma, base="max_h"):
    R, L = mu_leaf.shape
    # Independent baseline:
    q1 = q_leaf[:, :, None].expand(R, L, L)
    q2 = q_leaf[:, None, :].expand(R, L, L)
    P_ind = mu_leaf[:, :, None] * mu_leaf[:, None, :]
    H_ind = torch.sum(P_ind * h_bin_t(q1 + q2 - q1 * q2), dim=(1, 2))

    # Stateless F_gamma causal coupling on D prefix bits + tail:
    P_joint = torch.ones((R, 1, 1), dtype=torch.float64)
    p_bits = []
    for k in range(D):
        K = 1 << k
        mu_k1 = mu_leaf.view(R, 2 * K, L // (2 * K)).sum(dim=2).view(R, K, 2)
        mu_k = mu_k1.sum(dim=2)
        p_bits.append(mu_k1[:, :, 1].sum(dim=1))
        denom = torch.where(mu_k > 1e-15, mu_k, torch.ones_like(mu_k))
        q = mu_k1[:, :, 1] / denom
        x = q[:, :, None].expand(R, K, K)
        y = q[:, None, :].expand(R, K, K)
        z = F_gamma_rule(x, y, gamma, base)

        p00 = torch.clamp(1.0 - z, min=0.0)
        p01 = torch.clamp(z - x, min=0.0)
        p10 = torch.clamp(z - y, min=0.0)
        p11 = torch.clamp(x + y - z, min=0.0)
        P_next = torch.empty((R, K, 2, K, 2), dtype=torch.float64)
        P_next[:, :, 0, :, 0] = P_joint * p00
        P_next[:, :, 0, :, 1] = P_joint * p01
        P_next[:, :, 1, :, 0] = P_joint * p10
        P_next[:, :, 1, :, 1] = P_joint * p11
        P_joint = P_next.reshape(R, 2 * K, 2 * K)

    z_tail = F_gamma_rule(q1, q2, gamma, base)
    H_fg = torch.sum(P_joint * h_bin_t(z_tail), dim=(1, 2))
    H_A = torch.sum(mu_leaf * h_bin_t(q_leaf), dim=1)
    p_tail = torch.sum(mu_leaf * q_leaf, dim=1)
    all_p = torch.stack(p_bits + [p_tail], dim=1)
    max_p = torch.max(all_p, dim=1).values
    return H_ind, H_fg, H_A, max_p

print("=== 1. Testing STATELESS F_gamma ALONE on Depth-D Trees + Bern(q_leaf)^M tail ===", flush=True)
for base in ["max_h", "z_clamp"]:
    for gamma in [0.01, 0.1, 0.3]:
        print(f"\n--- F_gamma ALONE (base={base}, gamma={gamma}) ---", flush=True)
        for D in [1, 2, 3, 4]:
            L = 1 << D
            R = 128
            steps = 1000
            torch.manual_seed(6000 + D + int(gamma * 1000))
            mu_log = torch.randn((R, L), dtype=torch.float64, requires_grad=True)
            q_log = torch.randn((R, L), dtype=torch.float64, requires_grad=True)
            opt = torch.optim.Adam([mu_log, q_log], lr=0.06)
            for step in range(steps):
                opt.zero_grad()
                mu_l = torch.softmax(mu_log, dim=1)
                q_l = torch.sigmoid(q_log)
                H_ind, H_fg, H_A, max_p = eval_tree_F_gamma(mu_l, q_l, D, gamma, base)
                ng = (H_fg - H_A) / (gamma * torch.clamp(H_A, min=0.05))
                w_pen = 50.0 if step < 350 else (500.0 if step < 700 else 5000.0)
                pen = w_pen * torch.relu(ng + 1e-4) ** 2
                pen_H = 50.0 * torch.relu(0.05 - H_A) ** 2
                loss = torch.sum(max_p + pen + pen_H)
                loss.backward()
                opt.step()
            with torch.no_grad():
                mu_l = torch.softmax(mu_log, dim=1)
                q_l = torch.sigmoid(q_log)
                H_ind, H_fg, H_A, max_p = eval_tree_F_gamma(mu_l, q_l, D, gamma, base)
                ng = (H_fg - H_A) / (gamma * H_A)
                g_ind = (H_ind - H_A) / H_A
                valid = (ng <= 1e-3) & (H_A > 0.05)
                if not torch.any(valid):
                    print(f"  D={D}: NO counterexample! min ng={ng.min().item():+.5f}", flush=True)
                else:
                    mp_v = torch.where(valid, max_p, torch.full_like(max_p, 9.0))
                    idx = torch.argmin(mp_v).item()
                    print(f"  D={D}: min max_p = {max_p[idx].item():.6f}  (H_A={H_A[idx].item():.4f}, ng_fg={ng[idx].item():+.5f}, g_ind={g_ind[idx].item():+.5f})", flush=True)
                    ml = mu_l[idx].numpy()
                    ql = q_l[idx].numpy()
                    leaves = [(bin(u)[2:].zfill(D), round(float(ml[u]), 4), round(float(ql[u]), 4)) for u in range(L) if ml[u] > 1e-2]
                    print(f"       leaves: {leaves[:6]}", flush=True)

print("\n=== 2. Testing MAX(indep, STATELESS F_gamma) on Depth-D Trees ===", flush=True)
for base, gamma in [("max_h", 0.01), ("max_h", 0.1), ("z_clamp", 0.01), ("z_clamp", 0.1)]:
    print(f"\n--- MAX(indep, F_gamma(base={base}, gamma={gamma})) ---", flush=True)
    for D in [1, 2, 3, 4]:
        L = 1 << D
        R = 160
        steps = 1200
        torch.manual_seed(7000 + D + int(gamma * 1000))
        mu_log = torch.randn((R, L), dtype=torch.float64, requires_grad=True)
        q_log = torch.randn((R, L), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([mu_log, q_log], lr=0.06)
        for step in range(steps):
            opt.zero_grad()
            mu_l = torch.softmax(mu_log, dim=1)
            q_l = torch.sigmoid(q_log)
            H_ind, H_fg, H_A, max_p = eval_tree_F_gamma(mu_l, q_l, D, gamma, base)
            g_ind = (H_ind - H_A) / torch.clamp(H_A, min=0.05)
            g_fg = (H_fg - H_A) / (gamma * torch.clamp(H_A, min=0.05))
            g_max = torch.maximum(g_ind, g_fg)
            w_pen = 50.0 if step < 400 else (500.0 if step < 800 else 5000.0)
            pen = w_pen * torch.relu(g_max + 1e-4) ** 2
            pen_H = 50.0 * torch.relu(0.05 - H_A) ** 2
            loss = torch.sum(max_p + pen + pen_H)
            loss.backward()
            opt.step()
        with torch.no_grad():
            mu_l = torch.softmax(mu_log, dim=1)
            q_l = torch.sigmoid(q_log)
            H_ind, H_fg, H_A, max_p = eval_tree_F_gamma(mu_l, q_l, D, gamma, base)
            g_ind = (H_ind - H_A) / H_A
            g_fg = (H_fg - H_A) / (gamma * H_A)
            g_max = torch.maximum(g_ind, g_fg)
            valid = (g_max <= 1e-3) & (H_A > 0.05)
            if not torch.any(valid):
                print(f"  D={D}: NO counterexample! min g_max={g_max.min().item():+.5f}", flush=True)
            else:
                mp_v = torch.where(valid, max_p, torch.full_like(max_p, 9.0))
                idx = torch.argmin(mp_v).item()
                print(f"  D={D}: min max_p = {max_p[idx].item():.6f}  (H_A={H_A[idx].item():.4f}, g_ind={g_ind[idx].item():+.5f}, g_fg={g_fg[idx].item():+.5f})", flush=True)
                ml = mu_l[idx].numpy()
                ql = q_l[idx].numpy()
                leaves = [(bin(u)[2:].zfill(D), round(float(ml[u]), 4), round(float(ql[u]), 4)) for u in range(L) if ml[u] > 1e-2]
                print(f"       leaves: {leaves[:6]}", flush=True)
