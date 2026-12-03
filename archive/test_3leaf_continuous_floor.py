import math, numpy as np, torch

torch.set_num_threads(4)

def eval_J_and_H(mu, n):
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
    B = nu.shape[0]; N = 1 << n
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

def attack_3leaf_continuous(m, B=160, steps=700, seed=101, sym_root=False):
    """
    EXACT 3-leaf right-branch tree:
      mu_0 = delta_0 \otimes Z^K
      mu_1 = (1-q1) delta_0 \otimes X^K + q1 delta_1 \otimes Y^K
    where X, Y, Z are CONTINUOUS distributions in J_m!!
    """
    torch.manual_seed(seed)
    N = 1 << m
    idx = torch.arange(N)
    bmat = torch.stack([((idx >> (m - 1 - k)) & 1).to(torch.float64) for k in range(m)], dim=1)

    masks = []
    for r in range(3):
        mk = (torch.rand((B, N)) < 0.50).to(torch.float64)
        mk[:B//3] = 1.0
        for i in range(B):
            if mk[i].sum() < 2: mk[i, :3] = 1.0
        masks.append(mk)

    # Seed first 16 slots with exact killer masks for m=3!
    if m == 3:
        for i in range(16):
            masks[0][i] = torch.tensor([1,1,0,0,0,1,0,0], dtype=torch.float64) # X=[0,1,5]
            masks[1][i] = torch.tensor([0,0,0,0,1,1,0,1], dtype=torch.float64) # Y=[4,5,7]
            masks[2][i] = torch.tensor([1,0,1,0,0,0,0,1], dtype=torch.float64) # Z=[0,2,7]
    if m == 4:
        # Also seed first 16 slots with bit-1-forced Y and sparse X, Z
        for i in range(16):
            masks[1][i, :8] = 0.0; masks[1][i, 8:] = 1.0

    L = [(torch.randn((B, N), dtype=torch.float64) * 1.5).requires_grad_(True) for _ in range(3)]
    raw_p1 = (torch.randn(B, dtype=torch.float64) * 0.5).requires_grad_(True)
    raw_q1 = (torch.randn(B, dtype=torch.float64) * 0.5).requires_grad_(True)
    opt = torch.optim.Adam(L + [raw_p1, raw_q1], lr=0.04)

    best_obj = 9.0; best_info = None
    for step in range(steps):
        opt.zero_grad()
        X, Y, Z = [], None, None
        mus = []; vJs = []; Hs = []; Ps = []
        for r in range(3):
            ex = torch.exp(L[r] - L[r].max(dim=1, keepdim=True).values) * masks[r]
            mu = ex / ex.sum(dim=1, keepdim=True)
            vJ, H = eval_J_and_H(mu, m)
            mus.append(mu); vJs.append(vJ); Hs.append(H); Ps.append(mu @ bmat)
        X, Y, Z = mus
        HX, HY, HZ = Hs
        PX, PY, PZ = Ps

        q1 = 0.02 + 0.96 * torch.sigmoid(raw_q1)
        p1 = torch.full_like(q1, 0.5) if sym_root else (0.02 + 0.48 * torch.sigmoid(raw_p1))

        C_XY = compute_C_pair(X, Y, m)
        C_XZ = compute_C_pair(X, Z, m)
        C_YZ = compute_C_pair(Y, Z, m)

        # u=1 constraint: C(X, Y) <= min(HX, HY) (strict if q1 < 0.5)
        v_u1 = C_XY - torch.minimum(HX, HY) + 1e-4
        # root constraint:
        C_root = (1.0 - q1) * C_XZ + q1 * C_YZ
        H_right = (1.0 - q1) * HX + q1 * HY
        if sym_root:
            v_root = C_root - 0.5 * (HZ + H_right)
        else:
            v_root = C_root - torch.minimum(HZ, H_right) + 1e-4

        v_ent = 0.05 - torch.maximum(HZ, H_right)
        viol = torch.maximum(torch.maximum(vJs[0], vJs[1]), vJs[2])
        viol = torch.maximum(viol, torch.maximum(v_u1, torch.maximum(v_root, v_ent)))

        P_leaf = (1.0 - p1)[:, None] * PZ + p1[:, None] * ((1.0 - q1)[:, None] * PX + q1[:, None] * PY)
        if sym_root:
            all_p = torch.cat([(0.5 * q1)[:, None], P_leaf], dim=1)
        else:
            all_p = torch.cat([p1[:, None], (p1 * q1)[:, None], P_leaf], dim=1)
        obj = all_p.max(dim=1).values

        pen = 15.0 if step < 250 else (80.0 if step < 500 else 300.0)
        loss = (obj + pen * torch.clamp(viol + 1e-6, min=0.0)).sum()
        loss.backward(); opt.step()

        if step % 35 == 0 or step == steps - 1:
            with torch.no_grad():
                f = viol <= 1e-5
                if f.any():
                    fo = torch.where(f, obj, torch.full_like(obj, 9.0))
                    bi = int(torch.argmin(fo).item())
                    if fo[bi].item() < best_obj:
                        best_obj = fo[bi].item()
                        best_info = (all_p[bi].numpy().copy(), p1[bi].item(), q1[bi].item(),
                                     [Hs[r][bi].item() for r in range(3)],
                                     [Ps[r][bi].numpy().copy() for r in range(3)],
                                     (C_XY[bi].item(), C_XZ[bi].item(), C_YZ[bi].item()),
                                     [mus[r][bi].numpy().copy() for r in range(3)])
    tag = f"{'SymProd' if sym_root else 'SingleOrder-J'} 3-leaf CONT m={m}"
    print(f"[{tag}] MIN max_p = {best_obj:.6f}", flush=True)
    if best_info is not None:
        ap, bp1, bq1, hs, ps, cs, ms = best_info
        print(f"   all_p={np.round(ap, 5)} | p1={bp1:.4f}, q1={bq1:.4f} | Hs={np.round(hs,4)} | C(XY,XZ,YZ)={np.round(cs,4)}", flush=True)
        for name, p_arr, m_arr in zip(['X','Y','Z'], ps, ms):
            supp = [(bin(u)[2:].zfill(m), round(m_arr[u], 4)) for u in range(N) if m_arr[u] > 1e-3]
            print(f"   {name}: p={np.round(p_arr,4)} supp={supp[:8]}", flush=True)

attack_3leaf_continuous(m=3, B=160, steps=700, seed=101, sym_root=False)
attack_3leaf_continuous(m=3, B=160, steps=700, seed=102, sym_root=True)
attack_3leaf_continuous(m=4, B=96,  steps=600, seed=103, sym_root=False)
attack_3leaf_continuous(m=4, B=96,  steps=600, seed=104, sym_root=True)
