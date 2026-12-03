import math, itertools, numpy as np, torch

torch.set_num_threads(4)

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(xc * torch.log2(xc) + (1.0 - xc) * torch.log2(1.0 - xc))

def D_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return xc * (1.0 - xc) * torch.log2((1.0 - xc) / xc)

def h_np(x):
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc))

def D_np(x):
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return xc * (1.0 - xc) * np.log2((1.0 - xc) / xc)

def eval_thm34_torch(P, n):
    B = P.shape[0]
    cond_p = []; pref_p = []
    for k in range(n):
        m = 1 << k
        pr = P.view(B, 1 << (n - 1 - k), 2, m).sum(dim=1)
        p0 = pr[:, 0, :]; p1 = pr[:, 1, :]
        tot = p0 + p1; pref_p.append(tot)
        cond_p.append(p1 / torch.clamp(tot, min=1e-15))
    H = sum((pref_p[k] * h_t(cond_p[k])).sum(dim=1) for k in range(n))
    viol = torch.zeros(B, dtype=torch.float64)
    for k in range(n):
        m = 1 << k
        dk = (pref_p[k] * D_t(cond_p[k])).sum(dim=1)
        if k < n - 1:
            w_init = pref_p[k] * cond_p[k] * (1.0 - cond_p[k])
            J = torch.zeros((B, 2 * m, 2 * m), dtype=torch.float64)
            idx = torch.arange(m)
            J[:, idx, m + idx] = w_init; J[:, m + idx, idx] = w_init
            for i in range(k + 1, n):
                xi = cond_p[i].unsqueeze(2); yi = cond_p[i].unsqueeze(1)
                g = h_t(torch.maximum(xi, yi)) - 0.5 * (h_t(xi) + h_t(yi))
                dk = dk + (J * g).sum(dim=(1, 2))
                if i < n - 1:
                    p11 = torch.minimum(xi, yi); p00 = 1.0 - torch.maximum(xi, yi)
                    p10 = torch.relu(xi - yi); p01 = torch.relu(yi - xi)
                    J = torch.cat([torch.cat([J*p00, J*p01], dim=2), torch.cat([J*p10, J*p11], dim=2)], dim=1)
        viol = viol + torch.relu(dk)
    return H, viol

def permute_P_torch(P, n, perm):
    # Reorder bits: new bit k is old bit perm[k]
    M = 1 << n
    idx_map = []
    for y in range(M):
        # find old x corresponding to new y
        x = 0
        for k, b in enumerate(perm):
            if (y >> k) & 1: x |= (1 << b)
        idx_map.append(x)
    return P[:, idx_map]

print("=== PART 1: PURE THEOREM 34 (NO JAW 1!) ON GENERAL NON-UNIFORM n=3,4 DISTS ===", flush=True)
for n in [3, 4]:
    M = 1 << n
    bits = torch.tensor([[(x >> b) & 1 for b in range(n)] for x in range(M)], dtype=torch.float64)
    perms_list = [
        ("1-perm PURE Thm34", [tuple(range(n))]),
        ("2-perm (fwd+rev) PURE Thm34", [tuple(range(n)), tuple(reversed(range(n)))]),
        ("ALL cyclic perms PURE Thm34", [tuple((i + s) % n for i in range(n)) for s in range(n)]),
    ]
    for label, plist in perms_list:
        torch.manual_seed(42)
        B = 128
        logits = (torch.randn((B, M), dtype=torch.float64) * 2.5).requires_grad_(True)
        opt = torch.optim.Adam([logits], lr=0.06)
        best_p = 1.0; best_H = 0.0
        for step in range(600):
            opt.zero_grad()
            P = torch.softmax(logits, dim=1)
            p_max = (P @ bits).max(dim=1).values
            viol = torch.zeros(B, dtype=torch.float64)
            H = None
            for pm in plist:
                Pp = permute_P_torch(P, n, pm)
                Hp, vp = eval_thm34_torch(Pp, n)
                if H is None: H = Hp
                viol = viol + vp
            loss = (p_max + 80.0 * viol + 5.0 * torch.relu(0.10 - H)).sum()
            loss.backward(); opt.step()
            if step % 200 == 199:
                with torch.no_grad():
                    ok = (viol < 1e-5) & (H > 0.10)
                    if ok.any():
                        cand = torch.where(ok, p_max, torch.full_like(p_max, 9.0))
                        bi = int(torch.argmin(cand).item())
                        if cand[bi].item() < best_p:
                            best_p = cand[bi].item(); best_H = H[bi].item()
        print(f"  n={n} | {label:28s}: min p_max = {best_p:.6f} (H={best_H:.4f})", flush=True)

# ==============================================================================
# PART 2: AGGRESSIVE SA ON UNIFORM SUBSETS OF {0,1}^6 (p_max < 0.5) FOR 1-PERM THM 34!
# ==============================================================================
print("\n=== PART 2: AGGRESSIVE SA ON UNIFORM SUBSETS OF {0,1}^6 (p_max < 0.5) FOR 1-PERM THM 34 ===", flush=True)
def compute_Delta_all_k_np(P, n):
    cond_p = []; pref_p = []
    for k in range(n):
        m = 1 << k
        pr = P.reshape(1 << (n - 1 - k), 2, m).sum(axis=0)
        p0, p1 = pr[0], pr[1]
        tot = p0 + p1; pref_p.append(tot)
        cond_p.append(np.where(tot > 0, p1 / np.maximum(tot, 1e-30), 0.0))
    deltas = np.zeros(n, dtype=np.float64)
    for k in range(n):
        m = 1 << k
        dk = float(np.sum(pref_p[k] * D_np(cond_p[k])))
        if k < n - 1:
            w_init = pref_p[k] * cond_p[k] * (1.0 - cond_p[k])
            Jk = np.zeros((2*m, 2*m))
            idx = np.arange(m)
            Jk[idx, m + idx] = w_init; Jk[m + idx, idx] = w_init
            for i in range(k + 1, n):
                xi = cond_p[i][:, None]; yi = cond_p[i][None, :]
                g = h_np(np.maximum(xi, yi)) - 0.5 * (h_np(xi) + h_np(yi))
                dk += float(np.sum(Jk * g))
                if i < n - 1:
                    p11 = np.minimum(xi, yi); p00 = 1.0 - np.maximum(xi, yi)
                    p10 = np.maximum(0.0, xi - yi); p01 = np.maximum(0.0, yi - xi)
                    Jk = np.block([[Jk*p00, Jk*p01], [Jk*p10, Jk*p11]])
        deltas[k] = dk
    return deltas

rng = np.random.default_rng(2026)
n = 6
best_dk = 99.0; best_F = None; best_p = 1.0; best_dvec = None
for restart in range(40):
    while True:
        sz = int(rng.integers(5, 32))
        w = np.array([0.45 ** x.bit_count() for x in range(1 << n)], dtype=np.float64); w /= w.sum()
        F = set(rng.choice(1 << n, size=sz, replace=False, p=w).tolist())
        pmax = max(sum((x >> b) & 1 for x in F) / len(F) for b in range(n))
        if pmax < 0.5: break
    P = np.zeros(1 << n)
    for x in F: P[x] = 1.0 / len(F)
    d = compute_Delta_all_k_np(P, n)
    cur = float(np.max(d))
    for it in range(120):
        F2 = set(F)
        x = int(rng.integers(0, 1 << n))
        if x in F2 and len(F2) > 4: F2.remove(x)
        else: F2.add(x)
        pmax2 = max(sum((y >> b) & 1 for y in F2) / len(F2) for b in range(n))
        if pmax2 >= 0.5: continue
        P2 = np.zeros(1 << n)
        for y in F2: P2[y] = 1.0 / len(F2)
        d2 = compute_Delta_all_k_np(P2, n)
        v2 = float(np.max(d2))
        if v2 <= cur or rng.random() < 0.05:
            F = F2; cur = v2; pmax = pmax2; d = d2
            if cur < best_dk:
                best_dk = cur; best_F = sorted(F); best_p = pmax; best_dvec = d.copy()
print(f"  n=6 SA (4800 steps) uniform p_max<0.5: MIN max(Delta_k) = {best_dk:+.8f} (p={best_p:.4f}, |F|={len(best_F)})")
print(f"    Delta_k = {[round(float(v), 5) for v in best_dvec]}")
