import math, numpy as np, torch

def eval_padded_L1_como(mu, n):
    B = mu.shape[0]; N = 1 << n
    log_mu = torch.log2(torch.clamp(mu, min=1e-30))
    C_pad = torch.clamp(log_mu[:, :, None] - log_mu[:, None, :], min=0.0)
    H = torch.zeros((B, N), dtype=torch.float64)
    ms = [None]*(n+1); ms[n] = mu
    for k in range(n-1, -1, -1): ms[k] = ms[k+1].view(B, 1<<k, 2).sum(dim=2)
    max_viol = torch.full((B,), -1e9, dtype=torch.float64)
    for k in range(n-1, -1, -1):
        K = 1 << k
        m0 = ms[k+1].view(B, K, 2)[:, :, 0]; m1 = ms[k+1].view(B, K, 2)[:, :, 1]
        active = (m0 > 1e-9) & (m1 > 1e-9)
        idx0 = torch.arange(0, 2*K, 2); idx1 = torch.arange(1, 2*K, 2)
        viol_k = torch.where(active, C_pad[:, idx0, idx1] - H[:, idx1], torch.full_like(H[:, idx1], -1e9))
        max_viol = torch.maximum(max_viol, viol_k.max(dim=1).values)
        if k > 0:
            mk = ms[k]
            q = torch.where(mk > 1e-15, m1 / torch.where(mk > 1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
            qc = torch.clamp(q, 1e-12, 1.0 - 1e-12)
            hq = torch.where((q<1e-12)|(q>1-1e-12), torch.zeros_like(q), -qc*torch.log2(qc)-(1-qc)*torch.log2(1-qc))
            H2 = H.view(B, K, 2)
            H = hq + (1-q)*H2[:,:,0] + q*H2[:,:,1]
            x = q[:,:,None].expand(B,K,K); y = q[:,None,:].expand(B,K,K)
            mx = torch.maximum(x,y); mn = torch.minimum(x,y)
            xc = torch.clamp(mx, 1e-12, 1-1e-12)
            hb = torch.where((mx<1e-12)|(mx>1-1e-12), torch.zeros_like(mx), -xc*torch.log2(xc)-(1-xc)*torch.log2(1-xc))
            C4 = C_pad.view(B, K, 2, K, 2)
            C_pad = hb + (1-mx)*C4[:,:,0,:,0] + torch.clamp(y-x,min=0.0)*C4[:,:,0,:,1] + torch.clamp(x-y,min=0.0)*C4[:,:,1,:,0] + mn*C4[:,:,1,:,1]
    return max_viol

def eval_pairwise_C_H(mus, m):
    # mus: (B, L, 2^m) -> returns C: (B, L, L), H: (B, L)
    B, L, N = mus.shape
    H = -torch.sum(mus * torch.log2(torch.clamp(mus, min=1e-30)), dim=2)
    ms = [None]*(m+1); ms[m] = mus
    for k in range(m-1, -1, -1): ms[k] = ms[k+1].view(B, L, 1<<k, 2).sum(dim=3)
    C = torch.zeros((B, L, L, N, N), dtype=torch.float64)
    for k in range(m-1, -1, -1):
        K = 1 << k
        mk = ms[k]
        qk = torch.where(mk > 1e-15, ms[k+1].view(B, L, K, 2)[:,:,:,1] / torch.where(mk > 1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
        x = qk[:, :, None, :, None].expand(B, L, L, K, K)
        y = qk[:, None, :, None, :].expand(B, L, L, K, K)
        mx = torch.maximum(x, y); mn = torch.minimum(x, y)
        xc = torch.clamp(mx, 1e-12, 1-1e-12)
        hb = torch.where((mx<1e-12)|(mx>1-1e-12), torch.zeros_like(mx), -xc*torch.log2(xc)-(1-xc)*torch.log2(1-xc))
        C4 = C.view(B, L, L, K, 2, K, 2)
        C = hb + (1-mx)*C4[:,:,:,:,0,:,0] + torch.clamp(y-x,min=0.0)*C4[:,:,:,:,0,:,1] + torch.clamp(x-y,min=0.0)*C4[:,:,:,:,1,:,0] + mn*C4[:,:,:,:,1,:,1]
    return C[:, :, :, 0, 0], H

# 4-LEAF M -> INF (d=2 prefix with leaves 00, 01, 10, 11 -> nu_0, nu_1, nu_2, nu_3 on {0,1}^m)!
# Exact M->inf (Padded-L1-como) conditions for 2-bit prefix with conditional probs q_root, q_0, q_1:
#   Leaf internal: each nu_l satisfies (Padded-L1-como)
#   Node 0 (00 vs 01): C(0, 1) + (H1 - H0)_+ <= H1   <==> C(0, 1) <= min(H0, H1)
#   Node 1 (10 vs 11): C(2, 3) + (H3 - H2)_+ <= H3   <==> C(2, 3) <= min(H2, H3)
#   Root (0 vs 1): comonotonic coupling of bit 2 (q_0 vs q_1):
#     a00 = 1 - max(q_0, q_1) -> (0, 2): C(0, 2) + (H2 - H0)_+
#     a01 = max(0, q_1 - q_0) -> (0, 3): C(0, 3) + (H3 - H0)_+
#     a10 = max(0, q_0 - q_1) -> (1, 2): C(1, 2) + (H2 - H1)_+
#     a11 = min(q_0, q_1)     -> (1, 3): C(1, 3) + (H3 - H1)_+
#     Must be <= (1 - q_1)*H2 + q_1*H3!
for m in [2, 3]:
    N = 1 << m; L = 4; B = 200
    idx = torch.arange(N)
    bmat = torch.stack([((idx>>(m-1-k))&1).to(torch.float64) for k in range(m)], dim=1)
    rng = np.random.default_rng(77 + m); torch.manual_seed(77 + m)
    masks = torch.ones((B, L, N), dtype=torch.float64)
    for b in range(50, B):
        for l in range(L):
            mk = (rng.random(N) < 0.65).astype(np.float64)
            if mk.sum() < 2: mk[0] = mk[-1] = 1.0
            masks[b, l] = torch.tensor(mk)
    logits = (torch.randn((B, L, N), dtype=torch.float64) * 1.5).requires_grad_(True)
    aq = (torch.randn((B, 3), dtype=torch.float64) * 0.5).requires_grad_(True)
    opt = torch.optim.Adam([logits, aq], lr=0.05)

    best_mp = 1.0; best_info = None
    for step in range(450):
        opt.zero_grad()
        ex = torch.exp(logits - logits.max(dim=2, keepdim=True).values) * masks
        mus = ex / ex.sum(dim=2, keepdim=True)
        qr = torch.sigmoid(aq[:, 0]) * 0.5
        q0 = torch.sigmoid(aq[:, 1])
        q1 = torch.sigmoid(aq[:, 2])

        v_leaf = eval_padded_L1_como(mus.reshape(B*L, N), m).view(B, L).max(dim=1).values
        Cmat, Hmat = eval_pairwise_C_H(mus, m) # (B, 4, 4), (B, 4)
        # C_eff(a, b) = C(a, b) + (H_b - H_a)_+
        Ceff = Cmat + torch.clamp(Hmat[:, None, :] - Hmat[:, :, None], min=0.0)
        v_n0 = Ceff[:, 0, 1] - Hmat[:, 1]
        v_n1 = Ceff[:, 2, 3] - Hmat[:, 3]
        mx = torch.maximum(q0, q1); mn = torch.minimum(q0, q1)
        C_root = (1-mx)*Ceff[:,0,2] + torch.clamp(q1-q0,min=0.0)*Ceff[:,0,3] + torch.clamp(q0-q1,min=0.0)*Ceff[:,1,2] + mn*Ceff[:,1,3]
        H_1 = (1-q1)*Hmat[:, 2] + q1*Hmat[:, 3]
        v_root = C_root - H_1
        viol = torch.maximum(torch.maximum(v_leaf, torch.maximum(v_n0, v_n1)), v_root)

        w00 = (1-qr)*(1-q0); w01 = (1-qr)*q0; w10 = qr*(1-q1); w11 = qr*q1
        ws = torch.stack([w00, w01, w10, w11], dim=1) # (B, 4)
        p_pref2 = (1-qr)*q0 + qr*q1
        p_leaf = torch.matmul(mus, bmat) # (B, 4, m)
        p_suf = torch.sum(ws[:, :, None] * p_leaf, dim=1) # (B, m)
        mp = torch.maximum(torch.maximum(qr, p_pref2), p_suf.max(dim=1).values)

        pen = 10.0 if step < 150 else (50.0 if step < 300 else 200.0)
        loss = (mp + pen * torch.clamp(viol + 1e-5, min=0.0)).sum()
        loss.backward(); opt.step()

        with torch.no_grad():
            feas = viol <= 1e-5
            if feas.any():
                ff = torch.where(feas, mp, torch.full_like(mp, 9.0))
                bi = int(torch.argmin(ff).item())
                if ff[bi].item() < best_mp:
                    best_mp = ff[bi].item()
                    best_info = (qr[bi].item(), q0[bi].item(), q1[bi].item(), p_suf[bi].numpy(), Hmat[bi].numpy(), Cmat[bi].numpy())

    print(f"4-leaf M->inf (Padded-L1-como) m={m}: best feasible max_p = {best_mp:.6f}", flush=True)
    if best_info and best_mp < 0.499:
        qr_, q0_, q1_, ps_, Hm_, Cm_ = best_info
        print(f"  *** < 0.50 FOUND!! *** qr={qr_:.4f}, q0={q0_:.4f}, q1={q1_:.4f}, p_suf={np.round(ps_,4)}")
        print(f"  H={np.round(Hm_,4)}")
