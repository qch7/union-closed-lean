import math, numpy as np
import torch

def h_bin_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc)

def eval_tree_indep_and_gamma(mu_leaf, q_leaf, D, gamma=0.01, post_rule="max_h"):
    R, L = mu_leaf.shape
    # 1) Independent coupling on tail:
    # Since A, B are independent, P_joint_ind = mu_leaf[:, :, None] * mu_leaf[:, None, :] !
    q1 = q_leaf[:, :, None].expand(R, L, L)
    q2 = q_leaf[:, None, :].expand(R, L, L)
    z_ind = q1 + q2 - q1 * q2
    P_ind = mu_leaf[:, :, None] * mu_leaf[:, None, :]
    H_ind = torch.sum(P_ind * h_bin_t(z_ind), dim=(1, 2))

    # 2) gamma-causal coupling on D prefix bits + tail:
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
        z_lo = torch.maximum(x, y)
        z_hi = torch.clamp(x + y, max=1.0)
        z_in = x + y - x * y
        if post_rule == "max_h":
            z_off = torch.clamp(torch.full_like(x, 0.5), min=z_lo, max=z_hi)
        elif post_rule == "z_clamp":
            z_off = torch.minimum(z_in, torch.maximum(torch.full_like(x, 0.5), z_lo))
        elif post_rule == "indep":
            z_off = z_in
        z_diag = torch.maximum(x, torch.minimum(torch.full_like(x, 0.5), (1.0 + gamma) * x))
        eye = torch.eye(K, dtype=torch.bool)[None, :, :]
        z = torch.where(eye, z_diag, z_off)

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

    z_lo = torch.maximum(q1, q2)
    z_hi = torch.clamp(q1 + q2, max=1.0)
    if post_rule == "max_h":
        z_off = torch.clamp(torch.full_like(q1, 0.5), min=z_lo, max=z_hi)
    elif post_rule == "z_clamp":
        z_off = torch.minimum(z_ind, torch.maximum(torch.full_like(q1, 0.5), z_lo))
    elif post_rule == "indep":
        z_off = z_ind
    z_diag = torch.maximum(q1, torch.minimum(torch.full_like(q1, 0.5), (1.0 + gamma) * q1))
    eye_L = torch.eye(L, dtype=torch.bool)[None, :, :]
    z_tail = torch.where(eye_L, z_diag, z_off)

    H_gam = torch.sum(P_joint * h_bin_t(z_tail), dim=(1, 2))
    H_A = torch.sum(mu_leaf * h_bin_t(q_leaf), dim=1)
    p_tail = torch.sum(mu_leaf * q_leaf, dim=1)
    all_p = torch.stack(p_bits + [p_tail], dim=1)
    max_p = torch.max(all_p, dim=1).values
    return H_ind, H_gam, H_A, max_p

print("=== 1. Testing MAX(indep, gamma-causal) on Depth-D Trees + Bern(q_leaf)^M tail ===", flush=True)
for gamma, post_rule in [(0.005, "max_h"), (0.01, "max_h"), (0.05, "max_h"), (0.01, "z_clamp"), (0.01, "indep")]:
    print(f"\n--- max(indep, gamma={gamma} causal, post={post_rule}) ---", flush=True)
    for D in [1, 2, 3, 4]:
        L = 1 << D
        R = 160
        steps = 1200
        torch.manual_seed(5555 + D + int(gamma * 10000))
        mu_log = torch.randn((R, L), dtype=torch.float64, requires_grad=True)
        q_log = torch.randn((R, L), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([mu_log, q_log], lr=0.06)
        for step in range(steps):
            opt.zero_grad()
            mu_l = torch.softmax(mu_log, dim=1)
            q_l = torch.sigmoid(q_log)
            H_ind, H_gam, H_A, max_p = eval_tree_indep_and_gamma(mu_l, q_l, D, gamma, post_rule)
            g_ind = (H_ind - H_A) / torch.clamp(H_A, min=0.05)
            g_gam = (H_gam - H_A) / (gamma * torch.clamp(H_A, min=0.05))
            g_max = torch.maximum(g_ind, g_gam)
            w_pen = 50.0 if step < 400 else (500.0 if step < 800 else 5000.0)
            pen = w_pen * torch.relu(g_max + 1e-4) ** 2
            pen_H = 50.0 * torch.relu(0.05 - H_A) ** 2
            loss = torch.sum(max_p + pen + pen_H)
            loss.backward()
            opt.step()
        with torch.no_grad():
            mu_l = torch.softmax(mu_log, dim=1)
            q_l = torch.sigmoid(q_log)
            H_ind, H_gam, H_A, max_p = eval_tree_indep_and_gamma(mu_l, q_l, D, gamma, post_rule)
            g_ind = (H_ind - H_A) / H_A
            g_gam = (H_gam - H_A) / (gamma * H_A)
            g_max = torch.maximum(g_ind, g_gam)
            valid = (g_max <= 1e-3) & (H_A > 0.05)
            if not torch.any(valid):
                print(f"  D={D}: NO counterexample! min g_max={g_max.min().item():+.6f}", flush=True)
            else:
                mp_v = torch.where(valid, max_p, torch.full_like(max_p, 9.0))
                idx = torch.argmin(mp_v).item()
                print(f"  D={D}: min max_p = {max_p[idx].item():.6f}  (H_A={H_A[idx].item():.4f}, g_ind={g_ind[idx].item():+.5f}, g_gam={g_gam[idx].item():+.5f})", flush=True)
                ml = mu_l[idx].numpy()
                ql = q_l[idx].numpy()
                leaves = [(bin(u)[2:].zfill(D), round(float(ml[u]), 4), round(float(ql[u]), 4)) for u in range(L) if ml[u] > 1e-2]
                print(f"       leaves: {leaves[:6]}", flush=True)
