import math, numpy as np
import torch

def h_bin_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc)

def eval_tree_gamma_causal(mu_leaf, q_leaf, D, gamma=0.01, post_rule="max_h"):
    """
    Smooth, exact finite-gamma causal coupling on Depth-D tree + Bern(q_leaf)^M tail (M -> inf)!
    On diagonal (a_pref == b_pref):
      z_diag = min(0.5, x + gamma * x) if x < 0.5 else x
      (equivalently: max(x, min(0.5, (1 + gamma) * x)) !!)
      Notice: max(x, min(0.5, (1+gamma)*x)) is 100% CONTINUOUS AND PIECEWISE LINEAR in x!
    Off diagonal (a_pref != b_pref):
      - post_rule == "max_h": clamp(0.5, min=max(x,y), max=min(x+y, 1))
      - post_rule == "z_clamp": min(x+y-xy, max(0.5, max(x,y)))
      - post_rule == "gamma_all": use same rule everywhere? Wait: on (x, y) off-diag,
          we can use max_h OR z_clamp!
    And on the M tail bits (M -> inf):
      - On diagonal (u == v): z_tail = max(q_u, min(0.5, (1 + gamma) * q_u))!
      - Off diagonal (u != v): z_tail = post_rule(q_u, q_v)!
    """
    R, L = mu_leaf.shape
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
        z_ind = x + y - x * y
        if post_rule == "max_h":
            z_off = torch.clamp(torch.full_like(x, 0.5), min=z_lo, max=z_hi)
        elif post_rule == "z_clamp":
            z_off = torch.minimum(z_ind, torch.maximum(torch.full_like(x, 0.5), z_lo))
        elif post_rule == "gamma_blend":
            # Smoothly interpolate between comonotone (z_lo) and max_h!
            z_mh = torch.clamp(torch.full_like(x, 0.5), min=z_lo, max=z_hi)
            z_off = z_lo + gamma * (z_mh - z_lo)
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

    q1 = q_leaf[:, :, None].expand(R, L, L)
    q2 = q_leaf[:, None, :].expand(R, L, L)
    z_lo = torch.maximum(q1, q2)
    z_hi = torch.clamp(q1 + q2, max=1.0)
    z_ind = q1 + q2 - q1 * q2
    if post_rule == "max_h":
        z_off = torch.clamp(torch.full_like(q1, 0.5), min=z_lo, max=z_hi)
    elif post_rule == "z_clamp":
        z_off = torch.minimum(z_ind, torch.maximum(torch.full_like(q1, 0.5), z_lo))
    elif post_rule == "gamma_blend":
        z_mh = torch.clamp(torch.full_like(q1, 0.5), min=z_lo, max=z_hi)
        z_off = z_lo + gamma * (z_mh - z_lo)
    z_diag = torch.maximum(q1, torch.minimum(torch.full_like(q1, 0.5), (1.0 + gamma) * q1))
    eye_L = torch.eye(L, dtype=torch.bool)[None, :, :]
    z_tail = torch.where(eye_L, z_diag, z_off)

    H_lb = torch.sum(P_joint * h_bin_t(z_tail), dim=(1, 2))
    H_A = torch.sum(mu_leaf * h_bin_t(q_leaf), dim=1)
    p_tail = torch.sum(mu_leaf * q_leaf, dim=1)
    all_p = torch.stack(p_bits + [p_tail], dim=1)
    max_p = torch.max(all_p, dim=1).values
    return H_lb, H_A, max_p

for post_rule in ["max_h", "z_clamp"]:
    for gamma in [0.001, 0.01, 0.05]:
        print(f"\n=== gamma={gamma}, post_rule={post_rule} (ALONE!) on Depth-D Trees ===", flush=True)
        for D in [1, 2, 3, 4]:
            L = 1 << D
            R = 128
            steps = 1200
            torch.manual_seed(4040 + D + int(gamma * 10000))
            mu_log = torch.randn((R, L), dtype=torch.float64, requires_grad=True)
            q_log = torch.randn((R, L), dtype=torch.float64, requires_grad=True)
            opt = torch.optim.Adam([mu_log, q_log], lr=0.06)
            for step in range(steps):
                opt.zero_grad()
                mu_l = torch.softmax(mu_log, dim=1)
                q_l = torch.sigmoid(q_log)
                H_lb, H_A, max_p = eval_tree_gamma_causal(mu_l, q_l, D, gamma, post_rule)
                ngap = (H_lb - H_A) / (gamma * torch.clamp(H_A, min=0.05))
                w_pen = 50.0 if step < 400 else (500.0 if step < 800 else 5000.0)
                pen = w_pen * torch.relu(ngap + 1e-4) ** 2
                pen_H = 50.0 * torch.relu(0.05 - H_A) ** 2
                loss = torch.sum(max_p + pen + pen_H)
                loss.backward()
                opt.step()
            with torch.no_grad():
                mu_l = torch.softmax(mu_log, dim=1)
                q_l = torch.sigmoid(q_log)
                H_lb, H_A, max_p = eval_tree_gamma_causal(mu_l, q_l, D, gamma, post_rule)
                ngap = (H_lb - H_A) / (gamma * H_A)
                valid = (ngap <= 1e-3) & (H_A > 0.05)
                if not torch.any(valid):
                    print(f"  D={D}: NO counterexample! min ngap={ngap.min().item():+.6f}", flush=True)
                else:
                    mp_v = torch.where(valid, max_p, torch.full_like(max_p, 9.0))
                    idx = torch.argmin(mp_v).item()
                    print(f"  D={D}: min max_p = {max_p[idx].item():.6f}  (H_A={H_A[idx].item():.4f}, ngap={ngap[idx].item():+.5f})", flush=True)
                    ml = mu_l[idx].numpy()
                    ql = q_l[idx].numpy()
                    leaves = [(bin(u)[2:].zfill(D), round(float(ml[u]), 4), round(float(ql[u]), 4)) for u in range(L) if ml[u] > 1e-2]
                    print(f"       leaves: {leaves[:6]}", flush=True)
