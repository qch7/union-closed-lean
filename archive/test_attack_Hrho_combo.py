import math
import numpy as np
import torch

def h_bin_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc)

def H_rho_t(x, y, rho0):
    z_lo = torch.maximum(x, y)
    z_ind = x + y - x * y
    z_mix = (1.0 - rho0) * z_ind + rho0 * z_lo
    return torch.minimum(z_mix, torch.maximum(torch.full_like(x, 0.5), z_lo))

def eval_tree_Hrho(mu_leaf, q_leaf, D, rho0):
    R, L = mu_leaf.shape
    q1 = q_leaf[:, :, None].expand(R, L, L)
    q2 = q_leaf[:, None, :].expand(R, L, L)
    P_ind = mu_leaf[:, :, None] * mu_leaf[:, None, :]
    H_ind = torch.sum(P_ind * h_bin_t(q1 + q2 - q1 * q2), dim=(1, 2))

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
        z = H_rho_t(x, y, rho0)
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

    z_tail = H_rho_t(q1, q2, rho0)
    H_hr = torch.sum(P_joint * h_bin_t(z_tail), dim=(1, 2))
    H_A = torch.sum(mu_leaf * h_bin_t(q_leaf), dim=1)
    p_tail = torch.sum(mu_leaf * q_leaf, dim=1)
    all_p = torch.stack(p_bits + [p_tail], dim=1)
    max_p = torch.max(all_p, dim=1).values
    return H_ind, H_hr, H_A, max_p

print("=== PART 1: Depth D=3,4,5,6 adversarial trees against w0*indep + (1-w0)*H_{rho0} ===", flush=True)
configs = [
    (0.25, 0.40),
    (0.25, 0.50),
    (0.20, 0.45),
    (0.20, 0.50),
]

for rho0, w0 in configs:
    print(f"\n--- rho0={rho0:.2f}, w0={w0:.2f} ---", flush=True)
    for D in [3, 4, 5, 6]:
        L = 1 << D
        R = 120 if D <= 4 else (80 if D == 5 else 40)
        steps = 1200 if D <= 5 else 900
        torch.manual_seed(20200 + D + int(rho0*100) + int(w0*1000))
        mu_log = torch.randn((R, L), dtype=torch.float64, requires_grad=True)
        q_log = torch.randn((R, L), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([mu_log, q_log], lr=0.06)
        for step in range(steps):
            opt.zero_grad()
            mu_l = torch.softmax(mu_log, dim=1)
            q_l = torch.sigmoid(q_log)
            H_ind, H_hr, H_A, max_p = eval_tree_Hrho(mu_l, q_l, D, rho0)
            g_ind = (H_ind - H_A) / torch.clamp(H_A, min=0.05)
            g_hr  = (H_hr - H_A) / torch.clamp(H_A, min=0.05)
            obj = w0 * g_ind + (1.0 - w0) * g_hr
            w_pen = 50.0 if step < steps//3 else (500.0 if step < 2*steps//3 else 5000.0)
            loss = torch.sum(max_p + w_pen * torch.relu(obj + 1e-4)**2 + 50.0 * torch.relu(0.05 - H_A)**2)
            loss.backward()
            opt.step()
        with torch.no_grad():
            mu_l = torch.softmax(mu_log, dim=1)
            q_l = torch.sigmoid(q_log)
            H_ind, H_hr, H_A, max_p = eval_tree_Hrho(mu_l, q_l, D, rho0)
            g_ind = (H_ind - H_A) / H_A
            g_hr  = (H_hr - H_A) / H_A
            obj = w0 * g_ind + (1.0 - w0) * g_hr
            valid = (obj <= 1e-3) & (H_A > 0.05)
            if not torch.any(valid):
                print(f"  D={D}: NO counterexample! min obj={obj.min().item():+.5f}", flush=True)
            else:
                mp_v = torch.where(valid, max_p, torch.full_like(max_p, 9.0))
                idx = torch.argmin(mp_v).item()
                print(f"  D={D}: min max_p = {max_p[idx].item():.6f}  (H_A={H_A[idx].item():.4f}, g_ind={g_ind[idx].item():+.5f}, g_hr={g_hr[idx].item():+.5f})", flush=True)
                if D in (4, 5):
                    ml = mu_l[idx].numpy()
                    ql = q_l[idx].numpy()
                    top = sorted([(ml[u], bin(u)[2:].zfill(D), ql[u]) for u in range(L) if ml[u] > 1e-2], reverse=True)
                    print(f"       top leaves: {[(round(a,4), b, round(c,4)) for a,b,c in top[:7]]}", flush=True)

# ==============================================================================
# PART 2: General 2-bit block tails at leaves of Depth-D trees!
# Each leaf u has an ARBITRARY 2-bit distribution p_leaf[u] in Delta_3 (repeated M times)!
# ==============================================================================
print("\n=== PART 2: Depth-D trees with ARBITRARY 2-bit block tails (repeated M->inf) ===", flush=True)
def eval_tree_2bit_tail(mu_leaf, block2, D, rho0):
    """
    block2: (R, L, 4) for probabilities of (00, 01, 10, 11) in each leaf's repeated 2-bit block!
    """
    R, L = mu_leaf.shape
    # Prefix coupling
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
        z = H_rho_t(x, y, rho0)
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

    P_ind = mu_leaf[:, :, None] * mu_leaf[:, None, :]

    # For each pair of leaves (u, v), compute 2-bit block entropy under indep & H_rho!
    # Bit 1 prob in leaf u: q1[u] = p10 + p11
    # Bit 2 prob given bit1=0: q20[u] = p01 / (p00 + p01)
    # Bit 2 prob given bit1=1: q21[u] = p11 / (p10 + p11)
    p00_b, p01_b, p10_b, p11_b = block2[:,:,0], block2[:,:,1], block2[:,:,2], block2[:,:,3]
    q1 = p10_b + p11_b
    q20 = p01_b / torch.clamp(p00_b + p01_b, min=1e-12)
    q21 = p11_b / torch.clamp(p10_b + p11_b, min=1e-12)

    # Exact H(A) per 2-bit block
    H_block_u = -torch.sum(block2 * torch.log2(torch.clamp(block2, min=1e-15)), dim=2)
    H_A = torch.sum(mu_leaf * H_block_u, dim=1)

    # Marginals of tail bits 1 and 2
    pt1 = torch.sum(mu_leaf * q1, dim=1)
    pt2 = torch.sum(mu_leaf * (p01_b + p11_b), dim=1)
    max_p = torch.max(torch.stack(p_bits + [pt1, pt2], dim=1), dim=1).values

    # Pairwise (u, v) for indep and H_rho
    x1 = q1[:, :, None]; y1 = q1[:, None, :]
    x20 = q20[:, :, None]; x21 = q21[:, :, None]
    y20 = q20[:, None, :]; y21 = q21[:, None, :]

    # indep 2-bit block
    zi1 = x1 + y1 - x1 * y1
    hi_pair = (h_bin_t(zi1)
        + (1-x1)*(1-y1)*h_bin_t(x20 + y20 - x20*y20)
        + (1-x1)*y1    *h_bin_t(x20 + y21 - x20*y21)
        + x1*(1-y1)    *h_bin_t(x21 + y20 - x21*y20)
        + x1*y1        *h_bin_t(x21 + y21 - x21*y21))
    H_ind = torch.sum(P_ind * hi_pair, dim=(1, 2))

    # H_rho 2-bit block
    zh1 = H_rho_t(x1, y1, rho0)
    b00 = torch.clamp(1.0 - zh1, min=0.0)
    b01 = torch.clamp(zh1 - x1, min=0.0)
    b10 = torch.clamp(zh1 - y1, min=0.0)
    b11 = torch.clamp(x1 + y1 - zh1, min=0.0)
    hh_pair = (h_bin_t(zh1)
        + b00 * h_bin_t(H_rho_t(x20, y20, rho0))
        + b01 * h_bin_t(H_rho_t(x20, y21, rho0))
        + b10 * h_bin_t(H_rho_t(x21, y20, rho0))
        + b11 * h_bin_t(H_rho_t(x21, y21, rho0)))
    H_hr = torch.sum(P_joint * hh_pair, dim=(1, 2))
    return H_ind, H_hr, H_A, max_p

for rho0, w0 in [(0.25, 0.50), (0.25, 0.40)]:
    for D in [2, 3, 4]:
        L = 1 << D
        R = 100
        steps = 1200
        torch.manual_seed(30300 + D + int(w0*100))
        mu_log = torch.randn((R, L), dtype=torch.float64, requires_grad=True)
        b_log  = torch.randn((R, L, 4), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([mu_log, b_log], lr=0.06)
        for step in range(steps):
            opt.zero_grad()
            mu_l = torch.softmax(mu_log, dim=1)
            blk = torch.softmax(b_log, dim=2)
            H_ind, H_hr, H_A, max_p = eval_tree_2bit_tail(mu_l, blk, D, rho0)
            g_ind = (H_ind - H_A) / torch.clamp(H_A, min=0.05)
            g_hr  = (H_hr - H_A) / torch.clamp(H_A, min=0.05)
            obj = w0 * g_ind + (1.0 - w0) * g_hr
            w_pen = 50.0 if step < 400 else (500.0 if step < 800 else 5000.0)
            loss = torch.sum(max_p + w_pen * torch.relu(obj + 1e-4)**2 + 50.0 * torch.relu(0.05 - H_A)**2)
            loss.backward()
            opt.step()
        with torch.no_grad():
            mu_l = torch.softmax(mu_log, dim=1)
            blk = torch.softmax(b_log, dim=2)
            H_ind, H_hr, H_A, max_p = eval_tree_2bit_tail(mu_l, blk, D, rho0)
            g_ind = (H_ind - H_A) / H_A
            g_hr  = (H_hr - H_A) / H_A
            obj = w0 * g_ind + (1.0 - w0) * g_hr
            valid = (obj <= 1e-3) & (H_A > 0.05)
            if not torch.any(valid):
                print(f"  2-bit tail rho0={rho0}, w0={w0}, D={D}: NO counterexample! min obj={obj.min().item():+.5f}", flush=True)
            else:
                mp_v = torch.where(valid, max_p, torch.full_like(max_p, 9.0))
                idx = torch.argmin(mp_v).item()
                print(f"  2-bit tail rho0={rho0}, w0={w0}, D={D}: min max_p = {max_p[idx].item():.6f} (H_A={H_A[idx].item():.4f}, g_ind={g_ind[idx].item():+.5f}, g_hr={g_hr[idx].item():+.5f})", flush=True)
