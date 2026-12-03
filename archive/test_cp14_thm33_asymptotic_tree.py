import math, numpy as np, torch

torch.set_num_threads(4)

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(xc * torch.log2(xc) + (1.0 - xc) * torch.log2(1.0 - xc))

def D_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return xc * (1.0 - xc) * torch.log2((1.0 - xc) / xc)

def compute_split_matrix_torch(p_top, K):
    """Given prefix distribution p_top of shape (B, 2^K), compute the exact symmetric
    comonotone split weight matrix W_mat of shape (B, 2^K, 2^K) from Theorem 33:
    sum_{j=0}^{K-1} (propagate 2 * pref_p[j] * xj*(1-xj) on (u, u|1<<j) forward via comonotone coupling to depth K)."""
    B, M = p_top.shape
    cond_p = []
    pref_p = []
    for i in range(K):
        m = 1 << i
        pr = p_top.view(B, 1 << (K - 1 - i), 2, m).sum(dim=1)
        p0 = pr[:, 0, :]; p1 = pr[:, 1, :]
        tot = p0 + p1
        pref_p.append(tot)
        cond_p.append(p1 / torch.clamp(tot, min=1e-15))

    W_tot = torch.zeros((B, M, M), dtype=torch.float64)
    for j in range(K):
        mj = 1 << j
        m2 = 2 * mj
        J = torch.zeros((B, m2, m2), dtype=torch.float64)
        idx = torch.arange(mj)
        xj = cond_p[j]
        J[:, idx, idx + mj] = 2.0 * pref_p[j] * xj * (1.0 - xj)
        for i in range(j + 1, K):
            x = cond_p[i].unsqueeze(2)
            y = cond_p[i].unsqueeze(1)
            p11 = torch.minimum(x, y)
            p00 = 1.0 - torch.maximum(x, y)
            p10 = torch.relu(x - y)
            p01 = torch.relu(y - x)
            row0 = torch.cat([J * p00, J * p01], dim=2)
            row1 = torch.cat([J * p10, J * p11], dim=2)
            J = torch.cat([row0, row1], dim=1)
        W_tot = W_tot + J
    return W_tot

print("=== NUCLEAR ASYMPTOTIC (m -> infty) 2-LEVEL TREE TEST OF (JAW 1 + THEOREM 33) ===", flush=True)
for K in [1, 2, 3, 4]:
    M = 1 << K
    bits = torch.tensor([[(x >> b) & 1 for b in range(K)] for x in range(M)], dtype=torch.float64)
    for use_top_p in [True, False]:
        torch.manual_seed(42)
        B = 128
        l_raw = (torch.randn((B, M), dtype=torch.float64) * 1.8).requires_grad_(True)
        q_raw = (torch.randn((B, M), dtype=torch.float64) * 2.5).requires_grad_(True)
        opt = torch.optim.Adam([l_raw, q_raw], lr=0.05)
        best_p = 1.0; wit = None
        for step in range(900):
            opt.zero_grad()
            lam = torch.softmax(l_raw, dim=1) # (B, M)
            q = torch.sigmoid(q_raw) # (B, M)
            p_bot = (lam * q).sum(dim=1) # (B,)
            p_top_max = (lam @ bits).max(dim=1).values
            obj_p = torch.maximum(p_bot, p_top_max) if use_top_p else p_bot

            hq = h_t(q)
            H_bot = (lam * hq).sum(dim=1)
            # Jaw 1 on suffix (m -> infty):
            u_st = q.unsqueeze(2) + q.unsqueeze(1) - q.unsqueeze(2) * q.unsqueeze(1)
            HZ0 = ((lam.unsqueeze(2) * lam.unsqueeze(1)) * h_t(u_st)).sum(dim=(1, 2))
            v1 = torch.relu(HZ0 - H_bot)

            # Theorem 33 on suffix (m -> infty):
            W_mat = compute_split_matrix_torch(lam, K) # (B, M, M)
            delta_h = h_t(torch.maximum(q.unsqueeze(2), q.unsqueeze(1))) - 0.5 * (hq.unsqueeze(2) + hq.unsqueeze(1))
            Phi33_bot = (lam * D_t(q)).sum(dim=1) + (W_mat * delta_h).sum(dim=(1, 2))
            v2 = torch.relu(Phi33_bot)

            loss = (obj_p + 40.0 * (v1 + v2) + 5.0 * torch.relu(0.05 - H_bot)).sum()
            loss.backward(); opt.step()
            if step % 300 == 299:
                with torch.no_grad():
                    ok = (v1 < 1e-5) & (v2 < 1e-5) & (H_bot > 0.05)
                    if ok.any():
                        cand = torch.where(ok, obj_p, torch.full_like(obj_p, 9.0))
                        bi = int(torch.argmin(cand).item())
                        if cand[bi].item() < best_p:
                            best_p = cand[bi].item()
                            wit = (lam[bi].numpy().copy(), q[bi].numpy().copy(), p_bot[bi].item(), p_top_max[bi].item(), H_bot[bi].item())
        tag = "max(top,bot)" if use_top_p else "bot-only   "
        print(f"  K={K} ({M:2d} leaves), {tag}: min p = {best_p:.6f} | bot={wit[2]:.5f}, top_max={wit[3]:.5f}, H_bot={wit[4]:.4f}", flush=True)
        if not use_top_p and K in [2, 4]:
            idx = np.argsort(wit[0])[::-1][:4]
            print("     top leaves: " + ", ".join(f"s={s:0{K}b}(lam={wit[0][s]:.3f}, q={wit[1][s]:.4f})" for s in idx if wit[0][s]>0.01), flush=True)
