import math, numpy as np, torch

torch.set_num_threads(4)
phi = (1.0 + math.sqrt(5.0)) / 2.0
c0 = (3.0 - math.sqrt(5.0)) / 2.0

def h_np(x):
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc))

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(xc * torch.log2(xc) + (1.0 - xc) * torch.log2(1.0 - xc))

def K_t(a, b):
    return h_t(a * b) - 0.5 * phi * (a * h_t(b) + b * h_t(a))

# ==============================================================================
# EXACT UNCONDITIONAL ALL-n MASTER TEST (THEOREM 23 + THEOREM 26)!
#
#   We have TWO 100% PROVED all-n inequalities summed over i = 1..n (and
#   integrated over theta in (0, 1), where S\{i} ~ Bern(theta)^{n-1} with
#   theta ~ Unif[0,1] IS IDENTICALLY DISTRIBUTED to random prefix T_i^pi!!):
#
#   (Jaw 1): sum_i int_0^1 [ phi*(p_i - c0)*E[h(W_i)] - E[K(1-W_i, 1-W_i')] ] dtheta >= 0
#   (Jaw 2): sum_i [ (1-theta)*phi*E[(W_i-c0)_+ h(W_i)] - I_theta(p_i, r_i) ] >= 0  (for EVERY theta!)
#
#   Combine with multiplier Lam > 0 and w(theta) >= 0:
#   We want for ALL W in P([0, 1]) (with p = E[W], r = p + E[W(1-W)]):
#     G(W) := [Lam*(p - c_star) - phi*(p - c0)] * E[h(W)]
#             + E[K(1-W, 1-W')]
#             + w * (I_theta(p, r) - (1-theta)*phi * E[(W - c0)_+ * h(W)])  >=  0 !!
#
#   Step A: FIRST check 1-POINT W = q in (0, 1) to find optimal (Lam, w, c_star)!
# ==============================================================================
print("=== STEP A: 1-POINT W = q CHECK (FIND OPTIMAL Lam, w, c_star FOR EACH theta) ===", flush=True)
qs = np.concatenate([np.geomspace(1e-8, 1e-3, 100), np.linspace(1e-3, 1.0-1e-3, 2000), 1.0 - np.geomspace(1e-8, 1e-3, 100)[::-1]])
hq = h_np(qs)
Kq = h_np((1.0 - qs)**2) - phi * (1.0 - qs) * hq
rq = 2.0 * qs - qs**2
penq_base = phi * np.maximum(qs - c0, 0.0) * hq

best_params = {}
for th in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    Iq = h_np(th * qs + (1.0 - th) * rq) - th * hq - (1.0 - th) * h_np(rq)
    penq = (1.0 - th) * penq_base
    best_c = c0; best_lw = (phi, 0.0)
    for w in np.linspace(0.05, 3.0, 60):
        # Corner bounds on Lam:
        # At q->0: Lam * c <= 1
        # At q->1: Lam * (1 - c) >= 1 + w*(1-th)
        # Try Lam in [phi, 1.0/0.382]
        for Lam in np.linspace(phi, 2.62, 50):
            # Solve for max c such that G(q) >= 0 for all q!
            # G(q) = Lam*(q - c)*hq - phi*(q - c0)*hq + Kq + w*(Iq - penq) >= 0
            # <=> c <= q - (phi*(q-c0)*hq - Kq - w*(Iq - penq)) / (Lam * hq)
            c_bound = np.min(qs + (-phi*(qs - c0)*hq + Kq + w*(Iq - penq)) / (Lam * hq))
            if c_bound > best_c:
                best_c = c_bound; best_lw = (Lam, w)
    best_params[th] = (best_c, best_lw[0], best_lw[1])
    print(f"  theta={th:.1f}: 1-POINT MAX c_star = {best_c:.8f} (Lam={best_lw[0]:.4f}, w={best_lw[1]:.4f})", flush=True)

# ==============================================================================
# STEP B: NOW TEST FULL RANDOM VARIABLE W in P([0, 1]) (K = 2, 3, 5 POINTS)!!
#   HOLD YOUR BREATH!! DOES c_star STAY > 0.383175260 FOR *ALL* RANDOM W?!
# ==============================================================================
print("\n=== STEP B: FULL RANDOM VARIABLE W in P([0, 1]) ADVERSARIAL MINIMIZATION ===", flush=True)
def min_c_random_W(th, Lam, w, K_pts=4, B=256, steps=500, seed=42):
    torch.manual_seed(seed)
    q_raw = (torch.randn((B, K_pts), dtype=torch.float64) * 2.5).requires_grad_(True)
    p_raw = (torch.randn((B, K_pts), dtype=torch.float64) * 1.5).requires_grad_(True)
    opt = torch.optim.Adam([q_raw, p_raw], lr=0.05)
    best_c = 99.0; wit = None
    for step in range(steps):
        opt.zero_grad()
        W = torch.sigmoid(q_raw)
        prob = torch.softmax(p_raw, 1)
        hW = h_t(W)
        Eh = (prob * hW).sum(dim=1)
        p = (prob * W).sum(dim=1)
        r = p + (prob * W * (1.0 - W)).sum(dim=1)
        a = 1.0 - W
        EK = ((prob.unsqueeze(2) * prob.unsqueeze(1)) * K_t(a.unsqueeze(2), a.unsqueeze(1))).sum(dim=(1, 2))
        I_th = h_t(th * p + (1.0 - th) * r) - th * h_t(p) - (1.0 - th) * h_t(r)
        pen = (1.0 - th) * phi * (prob * torch.relu(W - c0) * hW).sum(dim=1)
        # c <= p + (-phi*(p - c0)*Eh + EK + w*(I_th - pen)) / (Lam * Eh)
        c_val = p + (-phi * (p - c0) * Eh + EK + w * (I_th - pen)) / torch.clamp(Lam * Eh, min=1e-6)
        loss = (c_val + 10.0 * torch.relu(1e-4 - Eh)).sum()
        loss.backward(); opt.step()
        if step % 100 == 0 or step == steps - 1:
            with torch.no_grad():
                ok = Eh > 1e-4
                if ok.any():
                    cv = torch.where(ok, c_val, torch.full_like(c_val, 99.0))
                    bi = int(torch.argmin(cv).item())
                    if cv[bi].item() < best_c:
                        best_c = cv[bi].item()
                        wit = (W[bi].numpy().copy(), prob[bi].numpy().copy(), p[bi].item(), Eh[bi].item(), EK[bi].item(), I_th[bi].item(), pen[bi].item())
    return best_c, wit

# Test optimal (Lam, w) at theta = 0.5, AND search (Lam, w) directly for random W!
for th in [0.2, 0.4, 0.5, 0.6, 0.8]:
    c1, Lam1, w1 = best_params[th]
    c_rand, wit = min_c_random_W(th, Lam1, w1, K_pts=4, B=256, steps=500, seed=100+int(10*th))
    print(f"  theta={th:.1f} (1pt Lam={Lam1:.3f}, w={w1:.3f}): 1pt c={c1:.6f} -> RAND W c={c_rand:.8f} | p={wit[2]:.4f}, Eh={wit[3]:.4f}, EK={wit[4]:.5f}, I={wit[5]:.5f}, pen={wit[6]:.5f}", flush=True)
    print(f"      W={np.round(wit[0], 4)}, prob={np.round(wit[1], 4)}", flush=True)

# Now tune (Lam, w) specifically for RANDOM W at theta = 0.5!
print("\n=== STEP C: OPTIMIZING (Lam, w) SPECIFICALLY FOR ALL RANDOM W AT theta = 0.5 ===", flush=True)
best_overall = 0.0; best_cfg = None
for Lam in [1.7, 1.85, 2.0, 2.15, 2.3, 2.45]:
    for w in [0.1, 0.25, 0.5, 0.8, 1.2]:
        c_r, wit = min_c_random_W(0.5, Lam, w, K_pts=4, B=128, steps=350, seed=777)
        if c_r > best_overall:
            best_overall = c_r; best_cfg = (Lam, w, wit)
        if c_r > 0.3820:
            print(f"  *** HIT!! Lam={Lam:.2f}, w={w:.2f}: c_rand={c_r:.8f} (p={wit[2]:.4f}, W={np.round(wit[0],3)}, prob={np.round(wit[1],3)})", flush=True)
print(f"BEST OVERALL at theta=0.5: c_rand = {best_overall:.8f} at Lam={best_cfg[0]}, w={best_cfg[1]}", flush=True)
