import math, numpy as np
import torch

def h_bin_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc)

def eval_tree_rule(mu_leaf, q_leaf, D, rule="z_clamp"):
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
        z_ind = x + y - x * y
        z_hi = torch.clamp(x + y, max=1.0)
        if rule == "z_clamp":
            # min(z_ind, max(0.5, z_lo))
            z = torch.minimum(z_ind, torch.maximum(torch.full_like(x, 0.5), z_lo))
        elif rule == "max_h":
            z = torch.clamp(torch.full_like(x, 0.5), min=z_lo, max=z_hi)
        elif rule == "indep":
            z = z_ind
        elif rule == "z_clamp_soft":
            # even gentler: 0.5 * z_ind + 0.5 * z_clamp
            zc = torch.minimum(z_ind, torch.maximum(torch.full_like(x, 0.5), z_lo))
            z = 0.5 * z_ind + 0.5 * zc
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

    q1 = q_leaf[:, :, None]
    q2 = q_leaf[:, None, :]
    z_lo = torch.maximum(q1, q2)
    z_ind = q1 + q2 - q1 * q2
    z_hi = torch.clamp(q1 + q2, max=1.0)
    if rule == "z_clamp":
        z_tail = torch.minimum(z_ind, torch.maximum(torch.full_like(q1 + q2, 0.5), z_lo))
    elif rule == "max_h":
        z_tail = torch.clamp(torch.full_like(q1 + q2, 0.5), min=z_lo, max=z_hi)
    elif rule == "indep":
        z_tail = z_ind
    elif rule == "z_clamp_soft":
        zc = torch.minimum(z_ind, torch.maximum(torch.full_like(q1 + q2, 0.5), z_lo))
        z_tail = 0.5 * z_ind + 0.5 * zc
    H_lb = torch.sum(P_joint * h_bin_t(z_tail), dim=(1, 2))
    H_A = torch.sum(mu_leaf * h_bin_t(q_leaf), dim=1)
    p_tail = torch.sum(mu_leaf * q_leaf, dim=1)
    all_p = torch.stack(p_bits + [p_tail], dim=1)
    max_p = torch.max(all_p, dim=1).values
    return H_lb, H_A, max_p

print("=== 1. Testing z_clamp ALONE on Depth-D Trees + Bern(q_leaf)^M tail ===")
for D in [1, 2, 3, 4, 5]:
    L = 1 << D
    R = 128 if D <= 4 else 64
    steps = 1200
    torch.manual_seed(2026 + D)
    mu_log = torch.randn((R, L), dtype=torch.float64, requires_grad=True)
    q_log = torch.randn((R, L), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([mu_log, q_log], lr=0.06)
    for step in range(steps):
        opt.zero_grad()
        mu_l = torch.softmax(mu_log, dim=1)
        q_l = torch.sigmoid(q_log)
        H_lb, H_A, max_p = eval_tree_rule(mu_l, q_l, D, "z_clamp")
        ngap = (H_lb - H_A) / torch.clamp(H_A, min=0.05)
        w_pen = 50.0 if step < 400 else (500.0 if step < 800 else 5000.0)
        pen = w_pen * torch.relu(ngap + 1e-4) ** 2
        pen_H = 50.0 * torch.relu(0.05 - H_A) ** 2
        loss = torch.sum(max_p + pen + pen_H)
        loss.backward()
        opt.step()
    with torch.no_grad():
        mu_l = torch.softmax(mu_log, dim=1)
        q_l = torch.sigmoid(q_log)
        H_lb, H_A, max_p = eval_tree_rule(mu_l, q_l, D, "z_clamp")
        ngap = (H_lb - H_A) / H_A
        valid = (ngap <= 1e-3) & (H_A > 0.05)
        if not torch.any(valid):
            print(f"  z_clamp D={D}: NO counterexample! min ngap={ngap.min().item():+.6f}", flush=True)
        else:
            mp_v = torch.where(valid, max_p, torch.full_like(max_p, 9.0))
            idx = torch.argmin(mp_v).item()
            H_ind, _, _ = eval_tree_rule(mu_l[idx:idx+1], q_l[idx:idx+1], D, "indep")
            ind_ngap = (H_ind[0] - H_A[idx]).item() / H_A[idx].item()
            print(f"  z_clamp D={D}: min max_p = {max_p[idx].item():.6f}  (H_A={H_A[idx].item():.4f}, zc_ngap={ngap[idx].item():+.5f}, indep_ngap={ind_ngap:+.5f})", flush=True)
            ml = mu_l[idx].numpy()
            ql = q_l[idx].numpy()
            leaves = [(bin(u)[2:].zfill(D), round(float(ml[u]), 4), round(float(ql[u]), 4)) for u in range(L) if ml[u] > 1e-2]
            print(f"       leaves: {leaves[:8]}", flush=True)

print("\n=== 2. Testing MAX(indep, max_h) AND MAX(indep, z_clamp) on Depth-D Trees ===")
for pair_name, r2 in [("max(indep, z_clamp)", "z_clamp"), ("max(indep, max_h)", "max_h")]:
    print(f"--- {pair_name} ---", flush=True)
    for D in [1, 2, 3, 4]:
        L = 1 << D
        R = 128
        steps = 1200
        torch.manual_seed(3030 + D)
        mu_log = torch.randn((R, L), dtype=torch.float64, requires_grad=True)
        q_log = torch.randn((R, L), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([mu_log, q_log], lr=0.06)
        for step in range(steps):
            opt.zero_grad()
            mu_l = torch.softmax(mu_log, dim=1)
            q_l = torch.sigmoid(q_log)
            H1, H_A, max_p = eval_tree_rule(mu_l, q_l, D, "indep")
            H2, _, _ = eval_tree_rule(mu_l, q_l, D, r2)
            ng1 = (H1 - H_A) / torch.clamp(H_A, min=0.05)
            ng2 = (H2 - H_A) / torch.clamp(H_A, min=0.05)
            ng_max = torch.maximum(ng1, ng2)
            w_pen = 50.0 if step < 400 else (500.0 if step < 800 else 5000.0)
            pen = w_pen * torch.relu(ng_max + 1e-4) ** 2
            pen_H = 50.0 * torch.relu(0.05 - H_A) ** 2
            loss = torch.sum(max_p + pen + pen_H)
            loss.backward()
            opt.step()
        with torch.no_grad():
            mu_l = torch.softmax(mu_log, dim=1)
            q_l = torch.sigmoid(q_log)
            H1, H_A, max_p = eval_tree_rule(mu_l, q_l, D, "indep")
            H2, _, _ = eval_tree_rule(mu_l, q_l, D, r2)
            ng1 = (H1 - H_A) / H_A
            ng2 = (H2 - H_A) / H_A
            ng_max = torch.maximum(ng1, ng2)
            valid = (ng_max <= 1e-3) & (H_A > 0.05)
            if not torch.any(valid):
                print(f"  D={D}: NO counterexample! min ng_max={ng_max.min().item():+.6f}", flush=True)
            else:
                mp_v = torch.where(valid, max_p, torch.full_like(max_p, 9.0))
                idx = torch.argmin(mp_v).item()
                print(f"  D={D}: min max_p = {max_p[idx].item():.6f}  (H_A={H_A[idx].item():.4f}, ind={ng1[idx].item():+.5f}, r2={ng2[idx].item():+.5f})", flush=True)
                ml = mu_l[idx].numpy()
                ql = q_l[idx].numpy()
                leaves = [(bin(u)[2:].zfill(D), round(float(ml[u]), 4), round(float(ql[u]), 4)) for u in range(L) if ml[u] > 1e-2]
                print(f"       leaves: {leaves[:8]}", flush=True)
