import math, itertools, numpy as np, torch

torch.set_num_threads(4)

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(xc * torch.log2(xc) + (1.0 - xc) * torch.log2(1.0 - xc))

def D_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return xc * (1.0 - xc) * torch.log2((1.0 - xc) / xc)

# ==============================================================================
# PART 1: 2-LEVEL ASYMPTOTIC TREE (K=1,2,3,4, m -> infty)
# Compare:
#   (A) PURE 1-perm Thm 34 (no Jaw 1!)
#   (B) 1-perm Thm 34 + Jaw 1
#   (C) 2-perm Thm 34 (Forward + Reversed Cov(q,h)<=0) ALONE (no Jaw 1!)
#   (D) 2-perm Thm 34 + Jaw 1
# ==============================================================================
print("=== PART 1: 2-LEVEL ASYMPTOTIC TREE FLOOR OF THEOREM 34 (1-PERM vs 2-PERM) ===", flush=True)
for K in [1, 2, 3, 4]:
    M = 1 << K
    bits = torch.tensor([[(x >> b) & 1 for b in range(K)] for x in range(M)], dtype=torch.float64)
    for label, use_jaw1, use_rev in [
        ("PURE 1-perm Thm34", False, False),
        ("1-perm Thm34 + Jaw1", True, False),
        ("PURE 2-perm Thm34 (Fwd+Rev)", False, True),
        ("2-perm Thm34 + Jaw1", True, True),
    ]:
        torch.manual_seed(42)
        B = 128
        l_raw = (torch.randn((B, M), dtype=torch.float64) * 1.8).requires_grad_(True)
        q_raw = (torch.randn((B, M), dtype=torch.float64) * 2.5).requires_grad_(True)
        opt = torch.optim.Adam([l_raw, q_raw], lr=0.05)
        best_p = 1.0; wit = None
        for step in range(800):
            opt.zero_grad()
            lam = torch.softmax(l_raw, dim=1)
            q = torch.sigmoid(q_raw)
            p_bot = (lam * q).sum(dim=1)
            p_top_max = (lam @ bits).max(dim=1).values
            obj_p = torch.maximum(p_bot, p_top_max)
            hq = h_t(q)
            H_bot = (lam * hq).sum(dim=1)

            cond_p = []; pref_p = []
            for k in range(K):
                m = 1 << k
                pr = lam.view(B, 1 << (K - 1 - k), 2, m).sum(dim=1)
                p0 = pr[:, 0, :]; p1 = pr[:, 1, :]
                tot = p0 + p1; pref_p.append(tot)
                cond_p.append(p1 / torch.clamp(tot, min=1e-15))

            viol = torch.zeros(B, dtype=torch.float64)
            # Suffix Thm34: E[D(q)] <= 0
            viol = viol + torch.relu((lam * D_t(q)).sum(dim=1))
            # Forward top bits k=0..K-1
            x = q.unsqueeze(2); y = q.unsqueeze(1)
            g_mat = h_t(torch.maximum(x, y)) - 0.5 * (hq.unsqueeze(2) + hq.unsqueeze(1))
            for k in range(K):
                m = 1 << k
                w_init = pref_p[k] * cond_p[k] * (1.0 - cond_p[k])
                J = torch.zeros((B, 2 * m, 2 * m), dtype=torch.float64)
                idx = torch.arange(m)
                J[:, idx, m + idx] = w_init; J[:, m + idx, idx] = w_init
                for i in range(k + 1, K):
                    xi = cond_p[i].unsqueeze(2); yi = cond_p[i].unsqueeze(1)
                    p11 = torch.minimum(xi, yi); p00 = 1.0 - torch.maximum(xi, yi)
                    p10 = torch.relu(xi - yi); p01 = torch.relu(yi - xi)
                    J = torch.cat([torch.cat([J*p00, J*p01], dim=2), torch.cat([J*p10, J*p11], dim=2)], dim=1)
                viol = viol + torch.relu((J * g_mat).sum(dim=(1, 2)))
            if use_jaw1:
                W_ind = lam.unsqueeze(2) * lam.unsqueeze(1)
                viol = viol + torch.relu((W_ind * h_t(x + y - x * y)).sum(dim=(1, 2)) - H_bot)
            if use_rev:
                cov = (lam * q * hq).sum(dim=1) - p_bot * H_bot
                viol = viol + torch.relu(cov)

            loss = (obj_p + 80.0 * viol + 5.0 * torch.relu(0.05 - H_bot)).sum()
            loss.backward(); opt.step()
            if step % 200 == 199:
                with torch.no_grad():
                    ok = (viol < 1e-5) & (H_bot > 0.05)
                    if ok.any():
                        cand = torch.where(ok, obj_p, torch.full_like(obj_p, 9.0))
                        bi = int(torch.argmin(cand).item())
                        if cand[bi].item() < best_p:
                            best_p = cand[bi].item()
                            wit = (p_bot[bi].item(), p_top_max[bi].item(), H_bot[bi].item())
        print(f"  K={K} | {label:28s}: min p = {best_p:.6f} (bot={wit[0]:.5f}, top={wit[1]:.5f}, H={wit[2]:.4f})", flush=True)

# ==============================================================================
# PART 2: CHECK ARBITRARY FIRST BIT b1 -> DOES STEP 2 STILL HAVE min_{b!=b1} E[D(X_b|A_{b1})] <= 0?
# ==============================================================================
print("\n=== PART 2: STEP-2 CONDITIONAL D-LEMMA CHECK ON ALL 3-BIT & 1000 4,5-BIT UC FAMILIES ===", flush=True)
def D_s(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return x * (1.0 - x) * math.log2((1.0 - x) / x)
def closure(gens):
    S = set(gens)
    while True:
        new = set(S)
        lst = list(S)
        for a in lst:
            for b in lst: new.add(a | b)
        if len(new) == len(S): return sorted(S)
        S = new

rng = np.random.default_rng(1234)
for n, cnt in [(4, 500), (5, 500)]:
    viols_any_b1 = 0; max_min_step2 = -99.0; ex = None
    for t in range(cnt):
        k_gen = rng.integers(2, n + 4)
        prob = rng.uniform(0.15, 0.55)
        gens = [0] + [sum((1<<b) for b in range(n) if rng.random() < prob) for _ in range(k_gen)]
        F = closure(gens)
        if len(F) < 2: continue
        for b1 in range(n):
            f0 = [x for x in F if not ((x >> b1) & 1)]
            f1 = [x for x in F if ((x >> b1) & 1)]
            best_s2 = 99.0
            for b2 in range(n):
                if b2 == b1: continue
                v = 0.0
                if f0:
                    p = sum((x >> b2) & 1 for x in f0) / len(f0)
                    v += (len(f0) / len(F)) * D_s(p)
                if f1:
                    p = sum((x >> b2) & 1 for x in f1) / len(f1)
                    v += (len(f1) / len(F)) * D_s(p)
                if v < best_s2: best_s2 = v
            if best_s2 > max_min_step2:
                max_min_step2 = best_s2; ex = (len(F), b1, F[:8])
            if best_s2 > 1e-10: viols_any_b1 += 1
    print(f"  n={n} ({cnt} UC x {n} choices of b1): viols = {viols_any_b1}/{cnt*n} | max(min_b2 E[D|A_b1]) = {max_min_step2:+.10f}", flush=True)
