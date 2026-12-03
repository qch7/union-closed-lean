import math, numpy as np, torch

torch.set_num_threads(4)

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(xc * torch.log2(xc) + (1.0 - xc) * torch.log2(1.0 - xc))

def solve_1var(name, mode):
    torch.manual_seed(42)
    B = 256; K = 12
    q_raw = (torch.randn((B, K), dtype=torch.float64) * 2.5).requires_grad_(True)
    l_raw = (torch.randn((B, K), dtype=torch.float64) * 1.5).requires_grad_(True)
    opt = torch.optim.Adam([q_raw, l_raw], lr=0.05)
    best_p = 1.0; wit = None
    for step in range(1500):
        opt.zero_grad()
        q = torch.sigmoid(q_raw)
        lam = torch.softmax(l_raw, dim=1)
        p = (lam * q).sum(dim=1)
        hq = h_t(q)
        Eh = (lam * hq).sum(dim=1)
        x = q.unsqueeze(2); y = q.unsqueeze(1)
        W = lam.unsqueeze(2) * lam.unsqueeze(1)
        viol = torch.zeros(B, dtype=torch.float64)
        if mode == "ind2":
            r = x + y - x * y
            viol = viol + torch.relu((W * h_t(r)).sum(dim=(1, 2)) - Eh)
        elif mode == "opt2":
            r = torch.clamp(torch.full_like(x, 0.5), min=torch.maximum(x, y), max=torch.clamp(x + y, max=1.0))
            viol = viol + torch.relu((W * h_t(r)).sum(dim=(1, 2)) - Eh)
        elif mode == "ind234":
            for k in [2, 3, 4]:
                # Exact k-fold independent union on K points? Use MC or tensor for k=2,3!
                pass
        elif mode == "opt2_and_ind3":
            r2 = torch.clamp(torch.full_like(x, 0.5), min=torch.maximum(x, y), max=torch.clamp(x + y, max=1.0))
            viol = viol + torch.relu((W * h_t(r2)).sum(dim=(1, 2)) - Eh)
            # 3-copy independent
            x3 = q[:, :, None, None]; y3 = q[:, None, :, None]; z3 = q[:, None, None, :]
            W3 = lam[:, :, None, None] * lam[:, None, :, None] * lam[:, None, None, :]
            r3 = 1.0 - (1.0 - x3) * (1.0 - y3) * (1.0 - z3)
            viol = viol + torch.relu((W3 * h_t(r3)).sum(dim=(1, 2, 3)) - Eh)
        elif mode == "opt2_and_opt3":
            r2 = torch.clamp(torch.full_like(x, 0.5), min=torch.maximum(x, y), max=torch.clamp(x + y, max=1.0))
            viol = viol + torch.relu((W * h_t(r2)).sum(dim=(1, 2)) - Eh)
            x3 = q[:, :, None, None]; y3 = q[:, None, :, None]; z3 = q[:, None, None, :]
            W3 = lam[:, :, None, None] * lam[:, None, :, None] * lam[:, None, None, :]
            mx3 = torch.maximum(torch.maximum(x3, y3), z3)
            sm3 = torch.clamp(x3 + y3 + z3, max=1.0)
            r3 = torch.clamp(torch.full_like(x3, 0.5), min=mx3, max=sm3)
            viol = viol + torch.relu((W3 * h_t(r3)).sum(dim=(1, 2, 3)) - Eh)
        elif mode == "ind2_and_ind3":
            r2 = x + y - x * y
            viol = viol + torch.relu((W * h_t(r2)).sum(dim=(1, 2)) - Eh)
            x3 = q[:, :, None, None]; y3 = q[:, None, :, None]; z3 = q[:, None, None, :]
            W3 = lam[:, :, None, None] * lam[:, None, :, None] * lam[:, None, None, :]
            r3 = 1.0 - (1.0 - x3) * (1.0 - y3) * (1.0 - z3)
            viol = viol + torch.relu((W3 * h_t(r3)).sum(dim=(1, 2, 3)) - Eh)

        loss = (p + 120.0 * viol + 5.0 * torch.relu(0.05 - Eh)).sum()
        loss.backward(); opt.step()
        if step % 300 == 299:
            with torch.no_grad():
                ok = (viol < 1e-7) & (Eh > 0.05)
                if ok.any():
                    cand = torch.where(ok, p, torch.full_like(p, 9.0))
                    bi = int(torch.argmin(cand).item())
                    if cand[bi].item() < best_p:
                        best_p = cand[bi].item()
                        wit = (q[bi].numpy().copy(), lam[bi].numpy().copy())
    qv, lv = wit
    idx = np.argsort(qv)
    pairs = [(round(float(qv[i]), 5), round(float(lv[i]), 5)) for i in idx if lv[i] > 1e-3]
    print(f"  {name:28s}: min p = {best_p:.9f} | sup={pairs}", flush=True)

for name, mode in [
    ("ind2 (Gilmer/Yu/Cambie)", "ind2"),
    ("ind2 + ind3", "ind2_and_ind3"),
    ("opt2 (Causal OPT k=2)", "opt2"),
    ("opt2 + ind3", "opt2_and_ind3"),
    ("opt2 + opt3", "opt2_and_opt3"),
]:
    solve_1var(name, mode)
