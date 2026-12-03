import math, numpy as np, torch

torch.set_num_threads(4)

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(xc * torch.log2(xc) + (1.0 - xc) * torch.log2(1.0 - xc))

def psi_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return xc * (1.0 - xc) * torch.log2((1.0 - xc) / xc)

print("=== 1-VARIABLE FLOOR OF JAW A (within-fiber) + JAW B (across-fiber) ===", flush=True)
for name, use_A_deriv, thetas_A, thetas_B, use_opt_B in [
    ("Jaw B (theta=0 only) [Gilmer]", False, [], [0.0], False),
    ("Jaw A (psi<=0) + Jaw B (theta=0) [Thm 24!]", True, [], [0.0], False),
    ("Jaw A (psi<=0) + Jaw B (theta=0, 0.5)", True, [], [0.0, 0.5], False),
    ("Jaw A (psi<=0) + Jaw B (theta=0,0.5,0.9,1)", True, [], [0.0, 0.5, 0.9, 1.0], False),
    ("Jaw A (all th) + Jaw B (theta=0)", True, [0.0, 0.5, 0.9], [0.0], False),
    ("Jaw A (all th) + Jaw B (all th)", True, [0.0, 0.5, 0.9], [0.0, 0.25, 0.5, 0.75, 0.9, 1.0], False),
    ("Jaw A (all th) + Jaw B (all th + OPT)", True, [0.0, 0.5, 0.9], [0.0, 0.25, 0.5, 0.75, 0.9, 1.0], True),
    ("Jaw A (th=0 only: h(2X-X^2)<=h(X)) + Jaw B (th=0)", False, [0.0], [0.0], False),
    ("Jaw A (th=0.5 only) + Jaw B (th=0, 0.5)", False, [0.5], [0.0, 0.5], False),
]:
    torch.manual_seed(42)
    B = 512; K = 8
    q_raw = (torch.randn((B, K), dtype=torch.float64) * 2.5).requires_grad_(True)
    l_raw = (torch.randn((B, K), dtype=torch.float64) * 1.5).requires_grad_(True)
    opt = torch.optim.Adam([q_raw, l_raw], lr=0.05)
    best_p = 1.0; wit = None
    for step in range(1200):
        opt.zero_grad()
        q = torch.sigmoid(q_raw)
        lam = torch.softmax(l_raw, dim=1)
        p = (lam * q).sum(dim=1)
        hq = h_t(q)
        Eh = (lam * hq).sum(dim=1)
        viol = torch.zeros(B, dtype=torch.float64)
        # Jaw A: within-fiber (X == Y)
        if use_A_deriv:
            Epsi = (lam * psi_t(q)).sum(dim=1)
            viol = viol + torch.relu(Epsi)
        for th in thetas_A:
            rA = q + (1.0 - th) * q * (1.0 - q)
            viol = viol + torch.relu((lam * h_t(rA)).sum(dim=1) - Eh)
        # Jaw B: across-fiber (X, Y iid)
        x = q.unsqueeze(2); y = q.unsqueeze(1)
        W = lam.unsqueeze(2) * lam.unsqueeze(1)
        for th in thetas_B:
            rB = th * torch.maximum(x, y) + (1.0 - th) * (x + y - x * y)
            viol = viol + torch.relu((W * h_t(rB)).sum(dim=(1, 2)) - Eh)
        if use_opt_B:
            r_opt = torch.clamp(torch.full_like(x, 0.5), min=torch.maximum(x, y), max=torch.clamp(x + y, max=1.0))
            viol = viol + torch.relu((W * h_t(r_opt)).sum(dim=(1, 2)) - Eh)
        loss = (p + 80.0 * viol + 5.0 * torch.relu(0.05 - Eh)).sum()
        loss.backward(); opt.step()
        if step % 300 == 299:
            with torch.no_grad():
                ok = (viol < 1e-6) & (Eh > 0.05)
                if ok.any():
                    cand = torch.where(ok, p, torch.full_like(p, 9.0))
                    bi = int(torch.argmin(cand).item())
                    if cand[bi].item() < best_p:
                        best_p = cand[bi].item()
                        wit = (q[bi].numpy().copy(), lam[bi].numpy().copy(), Eh[bi].item())
    qv, lv, eh = wit
    idx = np.argsort(qv)
    pairs = [(round(float(qv[i]), 4), round(float(lv[i]), 4)) for i in idx if lv[i] > 2e-3]
    print(f"  {name:50s}: min p = {best_p:.6f} | sup={pairs}", flush=True)
