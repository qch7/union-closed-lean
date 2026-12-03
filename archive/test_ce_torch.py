import torch, math

print("=== PyTorch Fast Search for min [E[-log2 mu(A U B)] - H(mu)] / H(mu) with H >= 0.2 ===", flush=True)

for n in [2, 3, 4, 5]:
    N = 1 << n
    bits = torch.tensor([[(x >> i) & 1 for i in range(n)] for x in range(N)], dtype=torch.float64)
    U_idx = torch.tensor([a | b for a in range(N) for b in range(N)], dtype=torch.long)

    for p_cap in [0.10, 0.20, 0.30, 0.38, 0.45, 0.49, 0.52]:
        torch.manual_seed(42 + n)
        B = 64
        logits = torch.randn(B, N, dtype=torch.float64) * 1.5
        logits.requires_grad_(True)
        opt = torch.optim.Adam([logits], lr=0.05)
        for step in range(400):
            opt.zero_grad()
            mu = torch.softmax(logits, dim=1)
            logmu = torch.log2(mu.clamp(min=1e-30))
            H = -(mu * logmu).sum(dim=1)
            P_ab = (mu.unsqueeze(2) * mu.unsqueeze(1)).reshape(B, N*N)
            P_c = torch.zeros(B, N, dtype=torch.float64)
            P_c.scatter_add_(1, U_idx.unsqueeze(0).expand(B, -1), P_ab)
            CE = -(P_c * logmu).sum(dim=1)
            max_p = (mu @ bits).max(dim=1).values
            pen_p = 200.0 * torch.relu(max_p - p_cap)**2
            pen_H = 50.0 * torch.relu(0.3 - H)**2
            loss = ((CE - H) / H.clamp(min=0.1) + pen_p + pen_H).sum()
            loss.backward()
            opt.step()

        with torch.no_grad():
            mu = torch.softmax(logits, dim=1)
            logmu = torch.log2(mu.clamp(min=1e-30))
            H = -(mu * logmu).sum(dim=1)
            P_ab = (mu.unsqueeze(2) * mu.unsqueeze(1)).reshape(B, N*N)
            P_c = torch.zeros(B, N, dtype=torch.float64)
            P_c.scatter_add_(1, U_idx.unsqueeze(0).expand(B, -1), P_ab)
            CE = -(P_c * logmu).sum(dim=1)
            max_p = (mu @ bits).max(dim=1).values
            valid = (max_p <= p_cap + 2e-3) & (H >= 0.1)
            if valid.any():
                ratios = (CE[valid] - H[valid]) / H[valid]
                idx = torch.argmin(ratios)
                best_val = float(ratios[idx])
                best_mp = float(max_p[valid][idx])
                best_H = float(H[valid][idx])
                best_mu = mu[valid][idx].numpy()
                print(f"  n={n}, p_cap={p_cap:.2f}: min (CE-H)/H = {best_val:+.6f} (max_p={best_mp:.4f}, H={best_H:.4f})", flush=True)
                if best_val < -1e-4:
                    top = sorted(enumerate(best_mu), key=lambda x: -x[1])[:6]
                    print(f"    NEG! top atoms: {[(bin(k), round(float(v), 4)) for k, v in top]}", flush=True)
                    break
            else:
                print(f"  n={n}, p_cap={p_cap:.2f}: no valid", flush=True)
