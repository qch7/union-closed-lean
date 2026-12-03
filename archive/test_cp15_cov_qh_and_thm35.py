import math, numpy as np, torch

torch.set_num_threads(4)

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(xc * torch.log2(xc) + (1.0 - xc) * torch.log2(1.0 - xc))

def D_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return xc * (1.0 - xc) * torch.log2((1.0 - xc) / xc)

print("=== TEST 1: 1-VAR FLOOR OF Cov(q, h(q))<=0 + E[D(q)]<=0 + Jaw B ===", flush=True)
for name, use_cov, use_D, thetas_B, use_opt in [
    ("Cov(q,h)<=0 ONLY", True, False, [], False),
    ("Cov(q,h)<=0 + E[D(q)]<=0 (PURE THM 34!)", True, True, [], False),
    ("Cov(q,h)<=0 + Jaw1 (th=0)", True, False, [0.0], False),
    ("Cov(q,h)<=0 + E[D(q)]<=0 + Jaw1 (th=0)", True, True, [0.0], False),
    ("Cov(q,h)<=0 + E[D(q)]<=0 + th in {0, 0.5}", True, True, [0.0, 0.5], False),
    ("Cov(q,h)<=0 + E[D(q)]<=0 + all th + OPT", True, True, [0.0, 0.25, 0.5, 0.75, 0.9, 1.0], True),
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
        if use_cov:
            cov = (lam * q * hq).sum(dim=1) - p * Eh
            viol = viol + torch.relu(cov)
        if use_D:
            viol = viol + torch.relu((lam * D_t(q)).sum(dim=1))
        x = q.unsqueeze(2); y = q.unsqueeze(1)
        W = lam.unsqueeze(2) * lam.unsqueeze(1)
        for th in thetas_B:
            rB = th * torch.maximum(x, y) + (1.0 - th) * (x + y - x * y)
            viol = viol + torch.relu((W * h_t(rB)).sum(dim=(1, 2)) - Eh)
        if use_opt:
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
    print(f"  {name:44s}: min p = {best_p:.6f} | sup={pairs}", flush=True)

# ==============================================================================
# TEST 2: DIRECT 1-LINE CHECK OF THEOREM 34 ALONE (Cov(q,h)<=0 + E[D(q)]<=0) ON 2-POINT {q1, q2}!
# ==============================================================================
print("\n=== TEST 2: CHECK ANALYTIC 2-POINT EXTREMIZER OF Cov(q,h)<=0 + E[D(q)]<=0 ===", flush=True)
# If q in {a, b} with a < b:
# Cov(q, h(q)) <= 0  <=>  h(b) <= h(a)  <=>  a + b >= 1!!
# WAIT A SECOND!! CHECK THAT!!
# For a 2-point distribution {a, b} with prob (1-t, t) and a < b:
#   Cov(q, h(q)) = t(1-t)(b - a)(h(b) - h(a)) <= 0  <=>  h(b) <= h(a)  <=>  a + b >= 1!!
# AND E[D(q)] = (1-t) D(a) + t D(b) <= 0!!
# Wait: if a < 0.5 and a + b >= 1, then b >= 1 - a > 0.5, so D(b) <= D(1 - a) = -D(a)?
# NO! D(x) peaks at x = 0.176, so for a = 0.05 and b = 0.95: D(0.95) = -D(0.05), so t >= 0.5 -> p >= 0.5!
# What if a = 0.30 (D=0.2567) and b = 0.80 (D=-0.3200)?
#   a + b = 1.10 >= 1!
#   t >= 0.2567 / (0.2567 + 0.3200) = 0.4451!
#   p = (1 - 0.4451)*0.30 + 0.4451*0.80 = 0.1665 + 0.3561 = 0.5226 > 0.500!!
# CHECK OVER ALL (a, b) with a < b and a + b >= 1!!
a_g = np.linspace(1e-4, 0.4999, 1000)
b_g = np.linspace(0.5001, 0.9999, 1000)
A, B = np.meshgrid(a_g, b_g, indexing='ij')
def D_np(x): return x * (1.0 - x) * np.log2((1.0 - x) / x)
ok = (A + B >= 1.0)
t_min = D_np(A) / (D_np(A) - D_np(B))
p_min = (1.0 - t_min) * A + t_min * B
p_ok = np.where(ok, p_min, 9.0)
idx = np.unravel_index(np.argmin(p_ok), p_ok.shape)
print(f"  2-point exact min of (Cov<=0 + E[D]<=0): min p = {p_ok[idx]:.10f} at a={A[idx]:.5f}, b={B[idx]:.5f}, t={t_min[idx]:.5f}")
