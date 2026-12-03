import math, numpy as np, torch

torch.set_num_threads(4)

def compute_Z_theta_dist(mu, n, thetas):
    # mu: (2^n,) probability tensor on {0,1}^n
    N = 1 << n
    # Precompute for each subset S (0..N-1) the conditional joint P(a,b | S)
    # Wait: for n <= 6, N <= 64, we can do this fast!
    # Actually: for each S in 0..N-1:
    #   group states by (a & S), sum mu(a) in each group = mu_S(g)
    #   for each pair (a, b) with (a & S) == (b & S): add mu(a)*mu(b)/mu_S(g) to z = a | b!
    # Even better: precompute for each S the map (a, b) -> z, OR for each fixed n build exact tensor!
    idx = np.arange(N)
    # Build Z_S[S, z] = sum_{a,b: a|b=z, (a&S)==(b&S)} mu[a]*mu[b]/mu_S[a&S]
    Z_S = torch.zeros((N, N), dtype=mu.dtype)
    for S in range(N):
        # group by key = a & S
        keys = idx & S
        # find unique keys
        uniq, inv = np.unique(keys, return_inverse=True)
        for u_idx in range(len(uniq)):
            members = np.where(inv == u_idx)[0]
            sub_mu = mu[members]
            denom = sub_mu.sum()
            if denom.item() < 1e-15:
                continue
            # outer product / denom
            outer = (sub_mu.unsqueeze(1) * sub_mu.unsqueeze(0)) / denom
            # scatter into z = a | b
            ms = members
            or_mat = ms[:, None] | ms[None, :]
            Z_S[S].index_add_(0, torch.tensor(or_mat.ravel(), dtype=torch.long), outer.ravel())
    # Weight each S by theta^|S| (1-theta)^(n-|S|)
    pop = torch.tensor([bin(S).count("1") for S in range(N)], dtype=mu.dtype)
    out = []
    for th in thetas:
        w = (th ** pop) * ((1.0 - th) ** (n - pop))
        z_dist = (w.unsqueeze(1) * Z_S).sum(dim=0)
        out.append(z_dist)
    return out

def entropy(p):
    pc = torch.clamp(p, min=1e-15)
    return -(p * torch.log2(pc)).sum()

# First sanity check on Bern(p)^n for n = 4!
print("=== SANITY CHECK ON Bern(p)^4 ===")
n = 4
N = 1 << n
pops = np.array([bin(x).count("1") for x in range(N)])
for p in [0.25, 0.35, 0.381966, 0.45, 0.49, 0.50]:
    mu_np = (p ** pops) * ((1.0 - p) ** (n - pops))
    mu = torch.tensor(mu_np, dtype=torch.float64)
    H_mu = entropy(mu).item()
    thetas = [0.0, 0.25, 0.5, 0.75, 0.9]
    zs = compute_Z_theta_dist(mu, n, thetas)
    hs = [entropy(z).item() for z in zs]
    print(f"  p={p:.6f}: H(mu)={H_mu:.5f} | H(Z_th): " + " ".join(f"th={t}:{h:.5f}" for t, h in zip(thetas, hs)))

# NOW: ADVERSARIAL OPTIMIZATION OF mu ON {0,1}^n (n = 2, 3, 4)
# Minimize max_k p_k(mu) subject to H(Z_theta(mu)) <= H(mu) for all theta in [0, 0.1, ..., 0.95]!
print("\n=== ADVERSARIAL SEARCH: min max_k p_k(mu) s.t. H(Z_theta(mu)) <= H(mu) forall theta ===")
for n in [2, 3, 4]:
    N = 1 << n
    # Precompute index structures for fast PyTorch autograd!
    # For each S, list of (members_tensor, or_flat_tensor)
    S_groups = []
    idx = np.arange(N)
    for S in range(N):
        keys = idx & S
        uniq, inv = np.unique(keys, return_inverse=True)
        grp = []
        for u_idx in range(len(uniq)):
            members = np.where(inv == u_idx)[0]
            or_mat = members[:, None] | members[None, :]
            grp.append((torch.tensor(members, dtype=torch.long), torch.tensor(or_mat.ravel(), dtype=torch.long)))
        S_groups.append(grp)
    pop_t = torch.tensor([bin(S).count("1") for S in range(N)], dtype=torch.float64)
    bit_mat = torch.tensor([[(x >> k) & 1 for k in range(n)] for x in range(N)], dtype=torch.float64) # (N, n)
    thetas = [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 0.95]
    W_mat = torch.stack([(th ** pop_t) * ((1.0 - th) ** (n - pop_t)) for th in thetas], dim=0) # (T, N)

    best_maxp = 99.0
    best_mu = None
    best_viol = 99.0
    torch.manual_seed(123 + n)
    for restart in range(15 if n <= 3 else 6):
        logits = (torch.randn(N, dtype=torch.float64) * 1.5).requires_grad_(True)
        opt = torch.optim.Adam([logits], lr=0.06)
        for step in range(350):
            opt.zero_grad()
            mu = torch.softmax(logits, dim=0)
            H_mu = -(mu * torch.log2(torch.clamp(mu, 1e-15))).sum()
            # Compute Z_S
            Z_S_rows = []
            for S in range(N):
                row = torch.zeros(N, dtype=torch.float64)
                for mem, or_flat in S_groups[S]:
                    sub = mu[mem]
                    den = sub.sum() + 1e-18
                    outer = (sub.unsqueeze(1) * sub.unsqueeze(0)) / den
                    row = row.index_add(0, or_flat, outer.ravel())
                Z_S_rows.append(row)
            Z_S = torch.stack(Z_S_rows, dim=0) # (N, N)
            Z_th = W_mat @ Z_S # (T, N)
            H_th = -(Z_th * torch.log2(torch.clamp(Z_th, 1e-15))).sum(dim=1)
            viol = torch.relu(H_th - H_mu)
            # Also require H_mu > 0.2 so not degenerate point mass
            p_vec = mu @ bit_mat
            max_p = p_vec.max()
            pen = 200.0 * (viol ** 2).sum() + 50.0 * viol.max() + 50.0 * torch.relu(0.15 - H_mu) ** 2
            loss = max_p + pen
            loss.backward()
            opt.step()
            with torch.no_grad():
                mv = (H_th - H_mu).max().item()
                if mv <= 1e-5 and H_mu.item() >= 0.15 and max_p.item() < best_maxp:
                    best_maxp = max_p.item()
                    best_mu = mu.numpy().copy()
                    best_viol = mv
    print(f"  n={n}: MIN max_p = {best_maxp:.6f} (max_viol={best_viol:.2e})")
    if best_mu is not None:
        print(f"       H(mu)={-(best_mu*np.log2(np.clip(best_mu,1e-15,1))).sum():.5f}, mu={np.round(best_mu, 4)}")
