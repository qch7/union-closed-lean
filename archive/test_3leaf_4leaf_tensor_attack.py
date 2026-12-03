import math, numpy as np, torch

torch.set_num_threads(4)

def eval_J_and_CH(mu, n):
    """Returns (max_v, H) for batch mu of shape (B, 2^n)."""
    B = mu.shape[0]; N = 1 << n
    C = torch.zeros((B, N, N), dtype=torch.float64)
    H = torch.zeros((B, N), dtype=torch.float64)
    ms = [None] * (n + 1); ms[n] = mu
    for k in range(n - 1, -1, -1):
        ms[k] = ms[k + 1].view(B, 1 << k, 2).sum(dim=2)
    max_v = torch.full((B,), -1e9, dtype=torch.float64)
    for k in range(n - 1, -1, -1):
        K = 1 << k
        m2 = ms[k + 1].view(B, K, 2)
        m0 = m2[:, :, 0]; m1 = m2[:, :, 1]; mk = ms[k]
        active = (m0 > 1e-9) & (m1 > 1e-9)
        idx0 = torch.arange(0, 2 * K, 2); idx1 = torch.arange(1, 2 * K, 2)
        C01 = C[:, idx0, idx1]; H0 = H[:, idx0]; H1 = H[:, idx1]
        lr = torch.log2(torch.clamp(m1, min=1e-30) / torch.clamp(m0, min=1e-30))
        vA = torch.where(active, C01 - H1, torch.full_like(C01, -1e9))
        vB = torch.where(active, C01 - H0 - lr, torch.full_like(C01, -1e9))
        max_v = torch.maximum(max_v, torch.maximum(vA, vB).max(dim=1).values)
        q = torch.where(mk > 1e-15, m1 / torch.where(mk > 1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
        qc = torch.clamp(q, 1e-12, 1.0 - 1e-12)
        hq = torch.where((q < 1e-12) | (q > 1.0 - 1e-12), torch.zeros_like(q),
                         -qc * torch.log2(qc) - (1.0 - qc) * torch.log2(1.0 - qc))
        H2 = H.view(B, K, 2)
        H = hq + (1.0 - q) * H2[:, :, 0] + q * H2[:, :, 1]
        if k > 0:
            x = q[:, :, None].expand(B, K, K); y = q[:, None, :].expand(B, K, K)
            mx = torch.maximum(x, y); mn = torch.minimum(x, y)
            xc = torch.clamp(mx, 1e-12, 1.0 - 1e-12)
            hb = torch.where((mx < 1e-12) | (mx > 1.0 - 1e-12), torch.zeros_like(mx),
                             -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc))
            C4 = C.view(B, K, 2, K, 2)
            C = hb + (1-mx)*C4[:,:,0,:,0] + torch.clamp(y-x,min=0.0)*C4[:,:,0,:,1] + torch.clamp(x-y,min=0.0)*C4[:,:,1,:,0] + mn*C4[:,:,1,:,1]
    return max_v, H[:, 0]

def compute_C_pair(nu, rho, n):
    """Exact comonotonic C(nu, rho) for batches of shape (B, 2^n)."""
    B = nu.shape[0]; N = 1 << n
    # build conditional probs q_nu[k], q_rho[k]
    mnu = [None] * (n + 1); mnu[n] = nu
    mrh = [None] * (n + 1); mrh[n] = rho
    for k in range(n - 1, -1, -1):
        mnu[k] = mnu[k + 1].view(B, 1 << k, 2).sum(dim=2)
        mrh[k] = mrh[k + 1].view(B, 1 << k, 2).sum(dim=2)
    C = torch.zeros((B, N, N), dtype=torch.float64)
    for k in range(n - 1, -1, -1):
        K = 1 << k
        m2a = mnu[k + 1].view(B, K, 2); mka = mnu[k]
        m2b = mrh[k + 1].view(B, K, 2); mkb = mrh[k]
        qa = torch.where(mka > 1e-15, m2a[:, :, 1] / torch.where(mka > 1e-15, mka, torch.ones_like(mka)), torch.zeros_like(mka))
        qb = torch.where(mkb > 1e-15, m2b[:, :, 1] / torch.where(mkb > 1e-15, mkb, torch.ones_like(mkb)), torch.zeros_like(mkb))
        x = qa[:, :, None].expand(B, K, K)
        y = qb[:, None, :].expand(B, K, K)
        mx = torch.maximum(x, y); mn = torch.minimum(x, y)
        xc = torch.clamp(mx, 1e-12, 1.0 - 1e-12)
        hb = torch.where((mx < 1e-12) | (mx > 1.0 - 1e-12), torch.zeros_like(mx),
                         -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc))
        C4 = C.view(B, K, 2, K, 2)
        C = hb + (1-mx)*C4[:,:,0,:,0] + torch.clamp(y-x,min=0.0)*C4[:,:,0,:,1] + torch.clamp(x-y,min=0.0)*C4[:,:,1,:,0] + mn*C4[:,:,1,:,1]
    return C[:, 0, 0]

def attack_4leaf_tensor(m, B=256, steps=900, seed=77, force_3leaf=False, strict_margin=0.0):
    """
    Depth-2 tree with K -> infty tensor powers of 4 leaves X00, X01, X10, X11 in J_m!
    (If force_3leaf=True: w11 = 0, q1 = 0, so leaves are X00, X01, X10.)
    """
    torch.manual_seed(seed)
    N = 1 << m
    idx = torch.arange(N)
    bmat = torch.stack([((idx >> (m - 1 - k)) & 1).to(torch.float64) for k in range(m)], dim=1)

    # Random sparse + dense masks for each of the 4 leaves
    masks = []
    for _ in range(4):
        mk = (torch.rand((B, N)) < 0.65).to(torch.float64)
        mk[:B//2] = 1.0
        for i in range(B):
            if mk[i].sum() < 2: mk[i, :3] = 1.0
        masks.append(mk)

    L = [(torch.randn((B, N), dtype=torch.float64) * 1.5).requires_grad_(True) for _ in range(4)]
    # Prefix params: p1 in (0.05, 0.49), q0 in (0.05, 0.95), q1 in (0.05, 0.95)
    raw_p1 = (torch.randn(B, dtype=torch.float64) * 0.5).requires_grad_(True)
    raw_q0 = (torch.randn(B, dtype=torch.float64) * 0.5).requires_grad_(True)
    raw_q1 = (torch.randn(B, dtype=torch.float64) * 0.5).requires_grad_(True)
    params = L + [raw_p1, raw_q0, raw_q1]
    opt = torch.optim.Adam(params, lr=0.04)

    best_obj = 99.0; best_info = None
    for step in range(steps):
        opt.zero_grad()
        X = []
        vJ_all = []
        H_all = []
        P_all = []
        for r in range(4):
            ex = torch.exp(L[r] - L[r].max(dim=1, keepdim=True).values) * masks[r]
            mu = ex / ex.sum(dim=1, keepdim=True)
            vJ, H = eval_J_and_CH(mu, m)
            X.append(mu); vJ_all.append(vJ); H_all.append(H); P_all.append(mu @ bmat)

        p1 = 0.05 + 0.44 * torch.sigmoid(raw_p1) # in (0.05, 0.49)
        q0 = 0.05 + 0.90 * torch.sigmoid(raw_q0)
        if force_3leaf:
            q1 = torch.zeros_like(q0)
        else:
            q1 = 0.05 + 0.90 * torch.sigmoid(raw_q1)

        p2 = (1.0 - p1) * q0 + p1 * q1
        # Root C_como per copy:
        C00_10 = compute_C_pair(X[0], X[2], m)
        C00_11 = compute_C_pair(X[0], X[3], m)
        C01_10 = compute_C_pair(X[1], X[2], m)
        C01_11 = compute_C_pair(X[1], X[3], m)
        mx = torch.maximum(q0, q1); mn = torch.minimum(q0, q1)
        C_root = (1.0 - mx) * C00_10 + torch.clamp(q1 - q0, min=0.0) * C00_11 + torch.clamp(q0 - q1, min=0.0) * C01_10 + mn * C01_11
        H_left = (1.0 - q0) * H_all[0] + q0 * H_all[1]
        H_right = (1.0 - q1) * H_all[2] + q1 * H_all[3]

        # Internal node u=0: C(X00, X01) <= min(H00, H01)
        C00_01 = compute_C_pair(X[0], X[1], m)
        v_u0 = C00_01 - torch.minimum(H_all[0], H_all[1])
        # Internal node u=1 (only active if not force_3leaf):
        if force_3leaf:
            v_u1 = torch.full_like(v_u0, -1e9)
            vJ_all[3] = torch.full_like(v_u0, -1e9)
        else:
            C10_11 = compute_C_pair(X[2], X[3], m)
            v_u1 = C10_11 - torch.minimum(H_all[2], H_all[3])
        # Root constraint: C_root <= min(H_left, H_right) - strict_margin
        v_root = C_root - torch.minimum(H_left, H_right) + strict_margin
        # Require non-trivial entropy so not all point masses
        v_ent = 0.05 - torch.maximum(H_left, H_right)

        viol = torch.maximum(torch.maximum(vJ_all[0], vJ_all[1]), torch.maximum(vJ_all[2], vJ_all[3]))
        viol = torch.maximum(viol, torch.maximum(v_u0, v_u1))
        viol = torch.maximum(viol, torch.maximum(v_root, v_ent))

        # Marginals of the full tree: p1, p2, and leaf marginals
        P_leaf = (1.0 - p1)[:, None] * ((1.0 - q0)[:, None] * P_all[0] + q0[:, None] * P_all[1]) + \
                 p1[:, None] * ((1.0 - q1)[:, None] * P_all[2] + q1[:, None] * P_all[3])
        all_p = torch.cat([p1[:, None], p2[:, None], P_leaf], dim=1)
        obj = all_p.max(dim=1).values

        pen = 15.0 if step < 300 else (80.0 if step < 600 else 300.0)
        loss = (obj + pen * torch.clamp(viol + 1e-6, min=0.0)).sum()
        loss.backward(); opt.step()

        if step % 30 == 0 or step == steps - 1:
            with torch.no_grad():
                f = viol <= 1e-5
                if f.any():
                    fo = torch.where(f, obj, torch.full_like(obj, 99.0))
                    bi = int(torch.argmin(fo).item())
                    if fo[bi].item() < best_obj:
                        best_obj = fo[bi].item()
                        best_info = (
                            all_p[bi].numpy().copy(),
                            (p1[bi].item(), q0[bi].item(), q1[bi].item()),
                            [H_all[r][bi].item() for r in range(4)],
                            [P_all[r][bi].numpy().copy() for r in range(4)],
                            (v_u0[bi].item(), v_u1[bi].item(), v_root[bi].item()),
                            [X[r][bi].numpy().copy() for r in range(4)]
                        )
    tag = f"{'3-leaf' if force_3leaf else '4-leaf'} tensor-limit m={m} (margin={strict_margin})"
    print(f"[{tag}] MIN max_p = {best_obj:.6f}")
    if best_info is not None:
        ap, (bp1, bq0, bq1), Hs, Ps, (vu0, vu1, vr), Xs = best_info
        print(f"   all_p = {np.round(ap, 5)} | p1={bp1:.4f}, q0={bq0:.4f}, q1={bq1:.4f}")
        print(f"   Hs = {[round(h, 4) for h in Hs]} | gaps=(u0:{vu0:.5f}, u1:{vu1:.5f}, root:{vr:.5f})")
        for r in range(3 if force_3leaf else 4):
            supp = [(bin(u)[2:].zfill(m), round(Xs[r][u], 4)) for u in range(1 << m) if Xs[r][u] > 1e-3]
            print(f"   leaf {r}: p={np.round(Ps[r], 4)} supp={supp[:8]}")

attack_4leaf_tensor(m=3, B=160, steps=600, seed=77, force_3leaf=True)
attack_4leaf_tensor(m=3, B=160, steps=600, seed=78, force_3leaf=False)
attack_4leaf_tensor(m=4, B=96, steps=500, seed=79, force_3leaf=True)
attack_4leaf_tensor(m=4, B=96, steps=500, seed=80, force_3leaf=False)
