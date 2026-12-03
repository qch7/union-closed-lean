import math
import numpy as np
import torch

def h_bin_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc)

# First: check the exact n=4 scalar-tilt extremizer under VECTOR tilt theta in R^4!
print("=== CHECK 1: Does VECTOR tilt theta in R^4 kill the n=4 scalar-tilt extremizer (p=0.3906)? ===", flush=True)
n = 4
N = 1 << n
idx_arr = torch.arange(N, dtype=torch.long)
bits = torch.stack([((idx_arr >> (n - 1 - k)) & 1).to(torch.float64) for k in range(n)], dim=1) # (N, n)
or_idx = (idx_arr[:, None] | idx_arr[None, :])

# Construct the n=4 extremizer from test_global_tilt_master.py
mu_ext = torch.zeros(N, dtype=torch.float64)
probs_dict = {'0011': 0.3507, '0100': 0.2256, '0101': 0.0149, '0110': 0.0157,
              '1000': 0.2282, '1001': 0.0140, '1010': 0.0155, '1100': 0.1192}
for s, v in probs_dict.items():
    mu_ext[int(s, 2)] = v
mu_ext = mu_ext / mu_ext.sum()

def eval_single_mu_thetas(mu0, thetas):
    """
    mu0: (N,)
    thetas: (M, n)
    Returns (M,) tensors: G_exact_cross, G_lb_cross, G_lb_jensen
    """
    M = thetas.shape[0]
    mu0_c = torch.clamp(mu0, min=1e-15)
    E0 = torch.matmul(mu0, bits) # (n,)
    dots = torch.matmul(thetas, bits.T) # (M, N)
    w = mu0[None, :] * torch.pow(2.0, -dots)
    Z = torch.sum(w, dim=1, keepdim=True)
    nu = w / torch.clamp(Z, min=1e-30)
    nu_c = torch.clamp(nu, min=1e-15)
    H_nu = -torch.sum(nu * torch.log2(nu_c), dim=1)
    H_cross = -torch.sum(nu * torch.log2(mu0_c)[None, :], dim=1)
    E_nu = torch.matmul(nu, bits) # (M, n)
    cost_j = torch.sum(thetas * (E0[None, :] - E_nu), dim=1)

    # Exact H(A_nu u B_nu)
    P_ab = nu[:, :, None] * nu[:, None, :]
    P_u = torch.zeros((M, N), dtype=torch.float64)
    P_u.scatter_add_(1, or_idx.view(1, N*N).expand(M, N*N), P_ab.view(M, N*N))
    H_u = -torch.sum(P_u * torch.log2(torch.clamp(P_u, min=1e-15)), dim=1)

    # Chain-rule H_lb^ind(nu)
    P_ind = torch.ones((M, 1, 1), dtype=torch.float64)
    H_lb = torch.zeros(M, dtype=torch.float64)
    for k in range(n):
        K = 1 << k
        rem = N // (2 * K)
        nu_k1 = nu.view(M, 2 * K, rem).sum(dim=2).view(M, K, 2)
        nu_k = nu_k1.sum(dim=2)
        denom = torch.where(nu_k > 1e-15, nu_k, torch.ones_like(nu_k))
        q = nu_k1[:, :, 1] / denom
        x = q[:, :, None].expand(M, K, K)
        y = q[:, None, :].expand(M, K, K)
        H_lb = H_lb + torch.sum(P_ind * h_bin_t(x + y - x * y), dim=(1, 2))
        if k < n - 1:
            Pn = torch.empty((M, K, 2, K, 2), dtype=torch.float64)
            Pn[:, :, 0, :, 0] = P_ind * (1-x)*(1-y)
            Pn[:, :, 0, :, 1] = P_ind * (1-x)*y
            Pn[:, :, 1, :, 0] = P_ind * x*(1-y)
            Pn[:, :, 1, :, 1] = P_ind * x*y
            P_ind = Pn.reshape(M, 2*K, 2*K)

    return H_u - H_cross, H_lb - H_cross, H_lb - H_nu - cost_j

# Optimize theta in R^4 on mu_ext!
for label, idx_out in [("G_exact_cross", 0), ("G_lb_cross", 1), ("G_lb_jensen", 2)]:
    torch.manual_seed(42)
    th = torch.randn((40, 4), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([th], lr=0.1)
    for _ in range(300):
        opt.zero_grad()
        outs = eval_single_mu_thetas(mu_ext, th)
        loss = -torch.sum(outs[idx_out])
        loss.backward()
        opt.step()
    with torch.no_grad():
        outs = eval_single_mu_thetas(mu_ext, th)
        best_i = torch.argmax(outs[idx_out]).item()
        print(f"  mu_ext {label:14s}: max over theta in R^4 = {outs[idx_out][best_i].item():+.6f} at theta={np.round(th[best_i].numpy(), 3)}", flush=True)

# ==============================================================================
# CHECK 2: Minimax Adversarial Search on n = 2, 3, 4!
# Adversary chooses mu0 on {0,1}^n (with max_i p_i as small as possible)
# Protagonist chooses optimal VECTOR theta in R^n (for each mu0, we include
#   BOTH a rich bank of 2^n + random thetas AND inner gradient ascent on theta!)
# ==============================================================================
print("\n=== CHECK 2: Adversarial Minimax Search against VECTOR TILT (theta in R^n) for n=2, 3, 4 ===", flush=True)

def minimax_vector_tilt(n, mode="G_lb_cross", R=30, outer_steps=250, inner_steps=20):
    N = 1 << n
    idx_a = torch.arange(N, dtype=torch.long)
    bmat = torch.stack([((idx_a >> (n - 1 - k)) & 1).to(torch.float64) for k in range(n)], dim=1)
    or_t = (idx_a[:, None] | idx_a[None, :])

    def eval_batch(mu0, theta):
        # mu0: (R, N), theta: (R, n)
        mu0_c = torch.clamp(mu0, min=1e-15)
        E0 = torch.matmul(mu0, bmat) # (R, n)
        dots = torch.matmul(theta, bmat.T) # (R, N)
        w = mu0 * torch.pow(2.0, -dots)
        Z = torch.sum(w, dim=1, keepdim=True)
        nu = w / torch.clamp(Z, min=1e-30)
        nu_c = torch.clamp(nu, min=1e-15)
        H_nu = -torch.sum(nu * torch.log2(nu_c), dim=1)
        H_cross = -torch.sum(nu * torch.log2(mu0_c), dim=1)
        E_nu = torch.matmul(nu, bmat)
        cost_j = torch.sum(theta * (E0 - E_nu), dim=1)
        H0 = -torch.sum(mu0 * torch.log2(mu0_c), dim=1)
        max_p = torch.max(E0, dim=1).values

        if mode == "G_exact_cross" or mode == "G_exact_jensen":
            P_ab = nu[:, :, None] * nu[:, None, :]
            P_u = torch.zeros((R, N), dtype=torch.float64)
            P_u.scatter_add_(1, or_t.view(1, N*N).expand(R, N*N), P_ab.view(R, N*N))
            H_u = -torch.sum(P_u * torch.log2(torch.clamp(P_u, min=1e-15)), dim=1)
            val = (H_u - H_cross) if mode == "G_exact_cross" else (H_u - H_nu - cost_j)
            return val, H0, max_p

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
                Pn[:, :, 0, :, 0] = P_ind * (1-x)*(1-y)
                Pn[:, :, 0, :, 1] = P_ind * (1-x)*y
                Pn[:, :, 1, :, 0] = P_ind * x*(1-y)
                Pn[:, :, 1, :, 1] = P_ind * x*y
                P_ind = Pn.reshape(R, 2*K, 2*K)
        val = (H_lb - H_cross) if mode == "G_lb_cross" else (H_lb - H_nu - cost_j)
        return val, H0, max_p

    torch.manual_seed(777 + n + hash(mode) % 1000)
    logits = torch.randn((R, N), dtype=torch.float64, requires_grad=True)
    # Maintain K_th candidate thetas per mu0!
    K_th = 6
    thetas = [torch.randn((R, n), dtype=torch.float64, requires_grad=True) for _ in range(K_th)]
    opt_mu = torch.optim.Adam([logits], lr=0.05)
    opt_th = torch.optim.Adam(thetas, lr=0.15)

    for step in range(outer_steps):
        # Inner maximization over thetas
        with torch.no_grad():
            mu0_det = torch.softmax(logits, dim=1)
        for _ in range(inner_steps):
            opt_th.zero_grad()
            loss_th = 0.0
            for th in thetas:
                val, _, _ = eval_batch(mu0_det, th)
                loss_th = loss_th - torch.sum(val)
            loss_th.backward()
            opt_th.step()

        # Outer minimization over mu0
        opt_mu.zero_grad()
        mu0 = torch.softmax(logits, dim=1)
        vals = []
        for th in thetas:
            v, H0, max_p = eval_batch(mu0, th.detach())
            vals.append(v / torch.clamp(H0, min=0.05))
        max_v = torch.stack(vals, dim=0).max(dim=0).values
        w_pen = 50.0 if step < 80 else (500.0 if step < 160 else 5000.0)
        loss_mu = torch.sum(max_p + w_pen * torch.relu(max_v + 1e-4)**2 + 50.0 * torch.relu(0.05 - H0)**2)
        loss_mu.backward()
        opt_mu.step()

    # Final thorough verification of every candidate mu0 with 60 fresh random theta starts!
    with torch.no_grad():
        mu0_final = torch.softmax(logits, dim=1)
    best_p = 9.0
    best_info = None
    for r in range(R):
        m_r = mu0_final[r]
        H0_r = float(-torch.sum(m_r * torch.log2(torch.clamp(m_r, min=1e-15))))
        p_r = float(torch.max(torch.matmul(m_r, bmat)))
        if H0_r < 0.05 or p_r >= best_p:
            continue
        # Optimize 30 fresh thetas for 150 steps
        th_v = torch.randn((30, n), dtype=torch.float64, requires_grad=True)
        op = torch.optim.Adam([th_v], lr=0.15)
        for _ in range(150):
            op.zero_grad()
            # Reuse eval_batch by expanding m_r
            mu_e = m_r[None, :].expand(30, N)
            mu0_c = torch.clamp(mu_e, min=1e-15)
            E0 = torch.matmul(mu_e, bmat)
            dots = torch.matmul(th_v, bmat.T)
            w = mu_e * torch.pow(2.0, -dots)
            nu = w / torch.clamp(torch.sum(w, dim=1, keepdim=True), min=1e-30)
            nu_c = torch.clamp(nu, min=1e-15)
            H_nu = -torch.sum(nu * torch.log2(nu_c), dim=1)
            H_cross = -torch.sum(nu * torch.log2(mu0_c), dim=1)
            E_nu = torch.matmul(nu, bmat)
            cost_j = torch.sum(th_v * (E0 - E_nu), dim=1)
            if mode in ("G_exact_cross", "G_exact_jensen"):
                P_ab = nu[:, :, None] * nu[:, None, :]
                P_u = torch.zeros((30, N), dtype=torch.float64)
                P_u.scatter_add_(1, or_t.view(1, N*N).expand(30, N*N), P_ab.view(30, N*N))
                H_u = -torch.sum(P_u * torch.log2(torch.clamp(P_u, min=1e-15)), dim=1)
                vv = (H_u - H_cross) if mode == "G_exact_cross" else (H_u - H_nu - cost_j)
            else:
                P_ind = torch.ones((30, 1, 1), dtype=torch.float64)
                H_lb = torch.zeros(30, dtype=torch.float64)
                for k in range(n):
                    K = 1 << k; rem = N // (2*K)
                    nu_k1 = nu.view(30, 2*K, rem).sum(dim=2).view(30, K, 2)
                    nu_k = nu_k1.sum(dim=2)
                    q = nu_k1[:, :, 1] / torch.where(nu_k > 1e-15, nu_k, torch.ones_like(nu_k))
                    x = q[:, :, None].expand(30, K, K); y = q[:, None, :].expand(30, K, K)
                    H_lb = H_lb + torch.sum(P_ind * h_bin_t(x + y - x*y), dim=(1, 2))
                    if k < n - 1:
                        Pn = torch.empty((30, K, 2, K, 2), dtype=torch.float64)
                        Pn[:,:,0,:,0] = P_ind*(1-x)*(1-y); Pn[:,:,0,:,1] = P_ind*(1-x)*y
                        Pn[:,:,1,:,0] = P_ind*x*(1-y);     Pn[:,:,1,:,1] = P_ind*x*y
                        P_ind = Pn.reshape(30, 2*K, 2*K)
                vv = (H_lb - H_cross) if mode == "G_lb_cross" else (H_lb - H_nu - cost_j)
            (-torch.sum(vv)).backward()
            op.step()
        max_val = float(vv.max().item()) / H0_r
        if max_val <= 1e-3:
            best_p = p_r
            mv = m_r.numpy()
            supp = [(bin(u)[2:].zfill(n), round(float(mv[u]), 4)) for u in range(N) if mv[u] > 1e-2]
            best_info = (p_r, H0_r, max_val, supp[:8])
    return best_info

for mode in ["G_exact_cross", "G_lb_cross", "G_lb_jensen"]:
    print(f"\n--- Vector-tilt minimax ({mode}) ---", flush=True)
    for n in [2, 3, 4]:
        info = minimax_vector_tilt(n, mode=mode, R=24, outer_steps=200, inner_steps=15)
        if info is None:
            print(f"  n={n}: NO counterexample found!", flush=True)
        else:
            p_r, H0_r, mv, supp = info
            print(f"  n={n}: min max_p = {p_r:.6f} (H0={H0_r:.4f}, sup_theta val/H0={mv:+.6f})  supp={supp}", flush=True)
