import math, numpy as np, torch

torch.set_num_threads(4)

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(xc * torch.log2(xc) + (1.0 - xc) * torch.log2(1.0 - xc))

def h_np(x):
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc))

print("=== TEST A: 1-VARIABLE I.I.D. SIMULTANEOUS FLOOR (NON-UNIFORM) ===", flush=True)
for name, thetas, use_opt in [
    ("theta=0 only (Gilmer)", [0.0], False),
    ("theta in {0, 0.5}", [0.0, 0.5], False),
    ("theta in {0, 0.3, 0.5, 0.7, 0.9, 1.0}", [0.0, 0.3, 0.5, 0.7, 0.9, 1.0], False),
    ("all thetas + OPT", [0.0, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0], True),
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
        x = q.unsqueeze(2); y = q.unsqueeze(1)
        W = lam.unsqueeze(2) * lam.unsqueeze(1)
        viol = torch.zeros(B, dtype=torch.float64)
        for th in thetas:
            r = th * torch.maximum(x, y) + (1.0 - th) * (x + y - x * y)
            Ehr = (W * h_t(r)).sum(dim=(1, 2))
            viol = viol + torch.relu(Ehr - Eh)
        if use_opt:
            r_opt = torch.clamp(torch.full_like(x, 0.5), min=torch.maximum(x, y), max=torch.clamp(x + y, max=1.0))
            Ehr = (W * h_t(r_opt)).sum(dim=(1, 2))
            viol = viol + torch.relu(Ehr - Eh)
        loss = (p + 60.0 * viol + 5.0 * torch.relu(0.05 - Eh)).sum()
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
    # clean witness
    qv, lv, eh = wit
    idx = np.argsort(qv)
    pairs = [(round(float(qv[i]), 5), round(float(lv[i]), 5)) for i in idx if lv[i] > 1e-3]
    print(f"  {name:38s}: min p = {best_p:.8f} | Eh={eh:.4f} | sup={pairs}", flush=True)

print("\n=== TEST B: 1-VARIABLE I.I.D. UNIFORM FLOOR (q in {c, 1-c}, h(q) = const!) ===", flush=True)
# Exact grid search over c in (0, 0.5), alpha in [0, 1]
cs = np.linspace(1e-4, 0.5, 1000)
alphas = np.linspace(0.0, 0.5, 1000)
C, A = np.meshgrid(cs, alphas, indexing='ij')
P = C + A * (1.0 - 2.0 * C)
hc = h_np(C)
for name, thetas, use_opt in [
    ("theta=0 only (Gilmer)", [0.0], False),
    ("theta in {0, 0.5}", [0.0, 0.5], False),
    ("theta in {0, 0.5, 0.9, 0.999}", [0.0, 0.5, 0.9, 0.999], False),
    ("all thetas + OPT", [0.0, 0.25, 0.5, 0.75, 0.9, 0.999], True),
]:
    ok = np.ones_like(P, dtype=bool)
    for th in thetas:
        r00 = th * C + (1.0 - th) * (2*C - C*C)
        r01 = th * (1.0 - C) + (1.0 - th) * (1.0 - C + C*C)
        r11 = th * (1.0 - C) + (1.0 - th) * (1.0 - C*C)
        Ehr = (1-A)**2 * h_np(r00) + 2*A*(1-A) * h_np(r01) + A**2 * h_np(r11)
        ok &= (Ehr <= hc + 1e-12)
    if use_opt:
        r00 = np.clip(0.5, C, np.minimum(1.0, 2*C))
        r01 = 1.0 - C  # max(c, 1-c) = 1-c >= 0.5
        r11 = 1.0 - C  # max(1-c, 1-c) = 1-c >= 0.5
        Ehr = (1-A)**2 * h_np(r00) + 2*A*(1-A) * h_np(r01) + A**2 * h_np(r11)
        ok &= (Ehr <= hc + 1e-12)
    P_ok = np.where(ok, P, 9.0)
    idx = np.unravel_index(np.argmin(P_ok), P_ok.shape)
    print(f"  {name:38s}: min p = {P_ok[idx]:.8f} at c={C[idx]:.5f}, alpha={A[idx]:.5f}", flush=True)

print("\n=== TEST C: 1-VARIABLE GENERAL PSD COUPLING J >= mu x mu (UNIFORM q in {c, 1-c}) ===", flush=True)
# For 2-point uniform distribution on {c, 1-c} with prob (1-a, a), ANY symmetric coupling J with J - p p^T >= 0
# has J = (1-rho) * (p p^T) + rho * diag(p), where rho in [0, 1]!
# Wait: for 2x2 symmetric nonnegative matrix with marginals (1-a, a):
# J = [[(1-a)^2 + d, a(1-a) - d], [a(1-a) - d, a^2 + d]], and J - p p^T = d * [[1, -1], [-1, 1]] >= 0 iff d >= 0!
# And nonnegativity requires d <= a(1-a)! So d = rho * a(1-a), rho in [0, 1]!
for name, thetas, use_opt in [
    ("theta in {0, 0.5, 0.999}", [0.0, 0.5, 0.999], False),
    ("all thetas + OPT", [0.0, 0.25, 0.5, 0.75, 0.9, 0.999], True),
]:
    best_p_all = 9.0; best_info = None
    for rho in np.linspace(0.0, 1.0, 101):
        ok = np.ones_like(P, dtype=bool)
        w00 = (1-A)**2 + rho * A * (1-A)
        w01 = 2 * A * (1-A) * (1.0 - rho)
        w11 = A**2 + rho * A * (1-A)
        for th in thetas:
            r00 = th * C + (1.0 - th) * (2*C - C*C)
            r01 = th * (1.0 - C) + (1.0 - th) * (1.0 - C + C*C)
            r11 = th * (1.0 - C) + (1.0 - th) * (1.0 - C*C)
            Ehr = w00 * h_np(r00) + w01 * h_np(r01) + w11 * h_np(r11)
            ok &= (Ehr <= hc + 1e-12)
        if use_opt:
            r00 = np.clip(0.5, C, np.minimum(1.0, 2*C))
            r01 = 1.0 - C
            r11 = 1.0 - C
            Ehr = w00 * h_np(r00) + w01 * h_np(r01) + w11 * h_np(r11)
            ok &= (Ehr <= hc + 1e-12)
        P_ok = np.where(ok, P, 9.0)
        idx = np.unravel_index(np.argmin(P_ok), P_ok.shape)
        if P_ok[idx] < best_p_all:
            best_p_all = P_ok[idx]
            best_info = (C[idx], A[idx], rho)
    print(f"  {name:38s}: min p = {best_p_all:.8f} at c={best_info[0]:.5f}, a={best_info[1]:.5f}, rho={best_info[2]:.3f}", flush=True)
