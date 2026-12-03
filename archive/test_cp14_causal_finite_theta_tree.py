import math, numpy as np, torch

torch.set_num_threads(4)

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(xc * torch.log2(xc) + (1.0 - xc) * torch.log2(1.0 - xc))

# ==============================================================================
# PART 1: EXACT 1-VARIABLE I.I.D. FLOOR OF CAUSAL-MIX INEQUALITY:
#   E_{X,Y iid}[ h(th*max(X,Y) + (1-th)*(X+Y-X*Y)) ] <= E[h(X)]
# ==============================================================================
print("=== PART 1: 1-VARIABLE I.I.D. FLOOR OF CAUSAL-MIX (theta in (0, 1)) ===", flush=True)
for th in [0.0, 0.2, 0.5, 0.7, 0.9, 0.99]:
    torch.manual_seed(42)
    B = 256; K = 6
    q_raw = (torch.randn((B, K), dtype=torch.float64) * 2.5).requires_grad_(True)
    l_raw = (torch.randn((B, K), dtype=torch.float64) * 1.5).requires_grad_(True)
    opt = torch.optim.Adam([q_raw, l_raw], lr=0.05)
    best_p = 1.0; wit = None
    for step in range(800):
        opt.zero_grad()
        q = torch.sigmoid(q_raw)
        lam = torch.softmax(l_raw, dim=1)
        p = (lam * q).sum(dim=1)
        hq = h_t(q)
        Eh = (lam * hq).sum(dim=1)
        x = q.unsqueeze(2); y = q.unsqueeze(1)
        r = th * torch.maximum(x, y) + (1.0 - th) * (x + y - x * y)
        Ehr = ((lam.unsqueeze(2) * lam.unsqueeze(1)) * h_t(r)).sum(dim=(1, 2))
        viol = torch.relu(Ehr - Eh)
        loss = (p + 40.0 * viol + 5.0 * torch.relu(0.05 - Eh)).sum()
        loss.backward(); opt.step()
        if step % 200 == 199:
            with torch.no_grad():
                ok = (viol < 1e-5) & (Eh > 0.05)
                if ok.any():
                    cand = torch.where(ok, p, torch.full_like(p, 9.0))
                    bi = int(torch.argmin(cand).item())
                    if cand[bi].item() < best_p:
                        best_p = cand[bi].item()
                        wit = (q[bi].numpy().copy(), lam[bi].numpy().copy(), Eh[bi].item())
    print(f"  iid theta={th:.2f}: min p = {best_p:.8f} | Eh={wit[2]:.4f}", flush=True)

# ==============================================================================
# PART 2: EXACT 2-LEVEL ASYMPTOTIC TREE FLOOR (K=1,2,3,4, m -> infty) OF FINITE-theta THEOREM 32!
# ==============================================================================
def propagate_causal_J(p_top, K, theta=0.5, mode='mix'):
    B, M = p_top.shape
    cond_p = []
    for i in range(K):
        m = 1 << i
        pr = p_top.view(B, 1 << (K - 1 - i), 2, m).sum(dim=1)
        p0 = pr[:, 0, :]; p1 = pr[:, 1, :]
        cond_p.append(p1 / torch.clamp(p0 + p1, min=1e-15))
    J = torch.ones((B, 1, 1), dtype=torch.float64)
    for i in range(K):
        x = cond_p[i].unsqueeze(2); y = cond_p[i].unsqueeze(1)
        if mode == 'mix':
            p11 = theta * torch.minimum(x, y) + (1.0 - theta) * (x * y)
            p00 = theta * (1.0 - torch.maximum(x, y)) + (1.0 - theta) * ((1.0 - x) * (1.0 - y))
            p10 = theta * torch.relu(x - y) + (1.0 - theta) * (x * (1.0 - y))
            p01 = theta * torch.relu(y - x) + (1.0 - theta) * ((1.0 - x) * y)
        elif mode == 'opt':
            r_lo = torch.maximum(x, y); r_hi = torch.clamp(x + y, max=1.0)
            r = torch.clamp(torch.full_like(x, 0.5), min=r_lo, max=r_hi)
            p00 = 1.0 - r; p11 = torch.relu(x + y - r); p10 = torch.relu(r - y); p01 = torch.relu(r - x)
        row0 = torch.cat([J * p00, J * p01], dim=2)
        row1 = torch.cat([J * p10, J * p11], dim=2)
        J = torch.cat([row0, row1], dim=1)
    return J

print("\n=== PART 2: CHECK PSD PROPERTY OF J(a, b) UNDER CAUSAL MIX(theta=0.5) ===", flush=True)
rng = np.random.default_rng(7)
min_eig_all = 99.0
for trial in range(200):
    p_rand = torch.tensor(rng.dirichlet(np.ones(16)), dtype=torch.float64).unsqueeze(0)
    J = propagate_causal_J(p_rand, 4, theta=0.5, mode='mix')[0].numpy()
    # Check J - p p^T eigenvalues!
    pv = p_rand[0].numpy()
    C = J - np.outer(pv, pv)
    eigs = np.linalg.eigvalsh(0.5 * (C + C.T))
    if eigs[0] < min_eig_all: min_eig_all = eigs[0]
print(f"  200 random 4-bit dists: min eigenvalue of (J_mix0.5 - p p^T) = {min_eig_all:+.8e}", flush=True)

print("\n=== PART 3: 2-LEVEL ASYMPTOTIC TREE (m -> infty) FLOOR OF FINITE-theta THEOREM 32 ===", flush=True)
for K in [1, 2, 3, 4]:
    M = 1 << K
    bits = torch.tensor([[(x >> b) & 1 for b in range(K)] for x in range(M)], dtype=torch.float64)
    for specs_name, specs in [
        ("mix(0.5) only", [('mix', 0.5)]),
        ("mix(0)+mix(0.5)+mix(0.8)", [('mix', 0.0), ('mix', 0.5), ('mix', 0.8)]),
        ("mix(0,0.5,0.9)+OPT", [('mix', 0.0), ('mix', 0.5), ('mix', 0.9), ('opt', 0.0)]),
    ]:
        torch.manual_seed(42)
        B = 128
        l_raw = (torch.randn((B, M), dtype=torch.float64) * 1.8).requires_grad_(True)
        q_raw = (torch.randn((B, M), dtype=torch.float64) * 2.5).requires_grad_(True)
        opt = torch.optim.Adam([l_raw, q_raw], lr=0.05)
        best_p = 1.0; wit = None
        for step in range(700):
            opt.zero_grad()
            lam = torch.softmax(l_raw, dim=1)
            q = torch.sigmoid(q_raw)
            p_bot = (lam * q).sum(dim=1)
            p_top_max = (lam @ bits).max(dim=1).values
            obj_p = torch.maximum(p_bot, p_top_max)
            hq = h_t(q)
            H_bot = (lam * hq).sum(dim=1)
            x = q.unsqueeze(2); y = q.unsqueeze(1)
            viol = torch.zeros(B, dtype=torch.float64)
            for mode, th in specs:
                J = propagate_causal_J(lam, K, theta=th, mode=mode)
                if mode == 'mix':
                    r = th * torch.maximum(x, y) + (1.0 - th) * (x + y - x * y)
                else:
                    r = torch.clamp(torch.full_like(x, 0.5), min=torch.maximum(x, y), max=torch.clamp(x + y, max=1.0))
                Ehr = (J * h_t(r)).sum(dim=(1, 2))
                viol = viol + torch.relu(Ehr - H_bot)
            loss = (obj_p + 40.0 * viol + 5.0 * torch.relu(0.05 - H_bot)).sum()
            loss.backward(); opt.step()
            if step % 200 == 199 or step == 699:
                with torch.no_grad():
                    ok = (viol < 1e-5) & (H_bot > 0.05)
                    if ok.any():
                        cand = torch.where(ok, obj_p, torch.full_like(obj_p, 9.0))
                        bi = int(torch.argmin(cand).item())
                        if cand[bi].item() < best_p:
                            best_p = cand[bi].item()
                            wit = (p_bot[bi].item(), p_top_max[bi].item(), H_bot[bi].item())
        print(f"  K={K}, {specs_name:24s}: min max(top,bot) = {best_p:.6f} (bot={wit[0]:.5f}, top={wit[1]:.5f}, H={wit[2]:.4f})", flush=True)
