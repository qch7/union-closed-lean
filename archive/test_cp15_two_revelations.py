import math, numpy as np, torch

torch.set_num_threads(4)

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(xc * torch.log2(xc) + (1.0 - xc) * torch.log2(1.0 - xc))

def h_np(x):
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc))

# ==============================================================================
# PART 1: EXACT CHECK OF 2-POINT NON-UNIFORM {(q, 1-a), (1, a)}
# ==============================================================================
print("=== PART 1: EXACT 2-POINT NON-UNIFORM {(q, 1-a), (1, a)} ===", flush=True)
qs = np.linspace(0.01, 0.499, 50000)
# For {(q, 1-a), (1, a)}, E[h(r_theta)] = (1-a)^2 h(q + (1-th)q(1-q)) <= (1-a) h(q)
# => 1 - a <= h(q) / max_th h(q + (1-th)q(1-q))
r_max = np.minimum(0.5, 2*qs - qs*qs)  # if 2q-q^2 >= 0.5, max_th h = h(0.5) = 1.0; else h(2q-q^2)
max_hr = h_np(r_max)
one_minus_a = h_np(qs) / max_hr
p_vals = 1.0 - one_minus_a * (1.0 - qs)
bi = int(np.argmin(p_vals))
print("  Exact min over {(q,1-a),(1,a)} for ALL theta in [0,1]:")
print(f"    min p = {p_vals[bi]:.10f} at q = {qs[bi]:.8f}, alpha = {1 - one_minus_a[bi]:.8f}, 2q-q^2 = {2*qs[bi]-qs[bi]**2:.6f}")
# Check OPT on the same distribution: r_opt(q,q) = clip(0.5, q, min(1, 2q)) = 0.5 for q >= 0.25!
r_opt = np.clip(0.5, qs, np.minimum(1.0, 2*qs))
p_opt = 1.0 - (h_np(qs) / h_np(r_opt)) * (1.0 - qs)
bi2 = int(np.argmin(p_opt))
print("  Exact min over {(q,1-a),(1,a)} for OPT:")
print(f"    min p = {p_opt[bi2]:.10f} at q = {qs[bi2]:.8f}, alpha = {1 - h_np(qs[bi2])/h_np(r_opt[bi2]):.8f}")

# ==============================================================================
# PART 2: MULTI-BLOCK UNIFORM ASYMPTOTIC MODEL!
# K macro-states (probs alpha_1..alpha_K), M coord groups (weights w_1..w_M)
# UNIFORMITY: sum_g w_g h(q_{s,g}) == H  for ALL s = 1..K!!
# Theorem 32 (even at worst-case independent macro-states J = alpha alpha^T!):
#   sum_g w_g sum_{s,t} alpha_s alpha_t h(r_theta(q_{s,g}, q_{t,g})) <= H  for all theta!
# ==============================================================================
print("\n=== PART 2: MULTI-BLOCK UNIFORM ASYMPTOTIC MODEL (UNIFORMITY: sum_g w_g h(q_{s,g}) = H) ===", flush=True)

for K, M in [(2, 2), (3, 3), (4, 4), (6, 6)]:
    for mode_name, thetas, use_opt in [
        ("theta=0 only (Gilmer)", [0.0], False),
        ("theta in {0, 0.5, 0.9, 0.99}", [0.0, 0.5, 0.9, 0.99], False),
        ("all thetas + OPT", [0.0, 0.25, 0.5, 0.75, 0.9, 0.99], True),
    ]:
        torch.manual_seed(123)
        B = 192
        a_raw = (torch.randn((B, K), dtype=torch.float64) * 1.5).requires_grad_(True)
        w_raw = (torch.randn((B, M), dtype=torch.float64) * 1.5).requires_grad_(True)
        q_raw = (torch.randn((B, K, M), dtype=torch.float64) * 2.5).requires_grad_(True)
        opt = torch.optim.Adam([a_raw, w_raw, q_raw], lr=0.05)
        best_p = 1.0; wit = None
        for step in range(1200):
            opt.zero_grad()
            alpha = torch.softmax(a_raw, dim=1)  # (B, K)
            w = torch.softmax(w_raw, dim=1)      # (B, M)
            q = torch.sigmoid(q_raw)             # (B, K, M)
            hq = h_t(q)                          # (B, K, M)
            # Per-state entropy H_s = sum_g w_g h(q_{s,g})
            H_s = (hq * w.unsqueeze(1)).sum(dim=2)  # (B, K)
            H_avg = (alpha * H_s).sum(dim=1)        # (B,)
            # UNIFORMITY PENALTY: H_s must equal H_avg for all s with alpha_s > 0 (or all s)
            unif_viol = (alpha * (H_s - H_avg.unsqueeze(1)).abs()).sum(dim=1) + (H_s - H_avg.unsqueeze(1)).abs().max(dim=1).values * 0.2
            # Bit probabilities p_g = sum_s alpha_s q_{s,g}
            p_g = (alpha.unsqueeze(2) * q).sum(dim=1)  # (B, M)
            p_max = p_g.max(dim=1).values
            # Theorem 32 constraints
            W_st = alpha.unsqueeze(2) * alpha.unsqueeze(1)  # (B, K, K)
            x = q.unsqueeze(2)  # (B, K, 1, M)
            y = q.unsqueeze(1)  # (B, 1, K, M)
            viol = torch.zeros(B, dtype=torch.float64)
            for th in thetas:
                r = th * torch.maximum(x, y) + (1.0 - th) * (x + y - x * y)
                # sum_g w_g sum_{s,t} alpha_s alpha_t h(r)
                Ehr_g = (W_st.unsqueeze(3) * h_t(r)).sum(dim=(1, 2))  # (B, M)
                Ehr = (w * Ehr_g).sum(dim=1)
                viol = viol + torch.relu(Ehr - H_avg)
            if use_opt:
                r_opt = torch.clamp(torch.full_like(x, 0.5), min=torch.maximum(x, y), max=torch.clamp(x + y, max=1.0))
                Ehr_g = (W_st.unsqueeze(3) * h_t(r_opt)).sum(dim=(1, 2))
                Ehr = (w * Ehr_g).sum(dim=1)
                viol = viol + torch.relu(Ehr - H_avg)
            loss = (p_max + 80.0 * viol + 80.0 * unif_viol + 5.0 * torch.relu(0.05 - H_avg)).sum()
            loss.backward(); opt.step()
            if step % 300 == 299:
                with torch.no_grad():
                    # Strict feasibility check
                    max_h_diff = (H_s - H_avg.unsqueeze(1)).abs().max(dim=1).values
                    ok = (viol < 1e-4) & (max_h_diff < 2e-3) & (H_avg > 0.05)
                    if ok.any():
                        cand = torch.where(ok, p_max, torch.full_like(p_max, 9.0))
                        bi = int(torch.argmin(cand).item())
                        if cand[bi].item() < best_p:
                            best_p = cand[bi].item()
                            wit = (alpha[bi].numpy().copy(), w[bi].numpy().copy(), q[bi].numpy().copy(), H_avg[bi].item(), max_h_diff[bi].item(), viol[bi].item())
        if wit is not None:
            print(f"  K={K},M={M} | {mode_name:28s}: min p_max = {best_p:.6f} (H={wit[3]:.4f}, dH={wit[4]:.1e}, v={wit[5]:.1e})", flush=True)
        else:
            print(f"  K={K},M={M} | {mode_name:28s}: NO FEASIBLE FOUND", flush=True)

