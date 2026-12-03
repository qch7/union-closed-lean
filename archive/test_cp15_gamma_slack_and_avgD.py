import math, itertools, numpy as np, torch

torch.set_num_threads(4)

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(xc * torch.log2(xc) + (1.0 - xc) * torch.log2(1.0 - xc))

def D_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return xc * (1.0 - xc) * torch.log2((1.0 - xc) / xc)

def D_s(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return x * (1.0 - x) * math.log2((1.0 - x) / x)

# ==============================================================================
# PART 1: EXACT 1-VAR FLOOR OF E[D(X)] <= gamma * E[h(X)] + JAW 1 (and + mix0.5)
# ==============================================================================
print("=== PART 1: GAMMA-SLACK FLOOR: E[D(X)] <= gamma * E[h(X)] + Jaw1 / mix(0, 0.5) ===", flush=True)
for gamma in [0.0, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20]:
    res = []
    for thetas in ([0.0], [0.0, 0.5]):
        torch.manual_seed(42)
        B = 256; K = 6
        q_raw = (torch.randn((B, K), dtype=torch.float64) * 2.5).requires_grad_(True)
        l_raw = (torch.randn((B, K), dtype=torch.float64) * 1.5).requires_grad_(True)
        opt = torch.optim.Adam([q_raw, l_raw], lr=0.05)
        best_p = 1.0
        for step in range(900):
            opt.zero_grad()
            q = torch.sigmoid(q_raw)
            lam = torch.softmax(l_raw, dim=1)
            p = (lam * q).sum(dim=1)
            hq = h_t(q)
            Eh = (lam * hq).sum(dim=1)
            Ed = (lam * D_t(q)).sum(dim=1)
            viol = torch.relu(Ed - gamma * Eh)
            x = q.unsqueeze(2); y = q.unsqueeze(1)
            W = lam.unsqueeze(2) * lam.unsqueeze(1)
            for th in thetas:
                r = th * torch.maximum(x, y) + (1.0 - th) * (x + y - x * y)
                viol = viol + torch.relu((W * h_t(r)).sum(dim=(1, 2)) - Eh)
            loss = (p + 80.0 * viol + 5.0 * torch.relu(0.05 - Eh)).sum()
            loss.backward(); opt.step()
            if step % 300 == 299:
                with torch.no_grad():
                    ok = (viol < 1e-6) & (Eh > 0.05)
                    if ok.any():
                        cand = torch.where(ok, p, torch.full_like(p, 9.0))
                        v = float(cand.min().item())
                        if v < best_p: best_p = v
        res.append(best_p)
    print(f"  gamma={gamma:.2f}: Jaw1 floor = {res[0]:.6f} | Jaw1+mix(0.5) floor = {res[1]:.6f}", flush=True)

# ==============================================================================
# PART 2: MAX OF avg_pi(D_pi) / H(U) ACROSS ALL 3-BIT & DIVERSE 4,5,6-BIT UC FAMILIES!
# ==============================================================================
print("\n=== PART 2: MAX OF avg_pi(D_pi) / H(U) ACROSS UC FAMILIES ===", flush=True)

def is_uc(F):
    S = set(F)
    for a in F:
        for b in F:
            if (a | b) not in S: return False
    return True

def closure(gens):
    S = set(gens)
    while True:
        new = set(S)
        lst = list(S)
        for a in lst:
            for b in lst: new.add(a | b)
        if len(new) == len(S): return sorted(S)
        S = new

def D_pi_fast(F, n, perm):
    groups = [F]
    total = 0.0
    invN = 1.0 / len(F)
    for b in perm:
        ng = []
        for g in groups:
            c1 = sum(1 for x in g if (x >> b) & 1)
            if 0 < c1 < len(g):
                total += (len(g) * invN) * D_s(c1 / len(g))
                ng.append([x for x in g if not ((x >> b) & 1)])
                ng.append([x for x in g if ((x >> b) & 1)])
            else:
                ng.append(g)
        groups = ng
    return total

def avg_D_pi(F, n, n_samp=None):
    if n_samp is None:
        vals = [D_pi_fast(F, n, p) for p in itertools.permutations(range(n))]
    else:
        rng_l = np.random.default_rng(42)
        vals = [D_pi_fast(F, n, rng_l.permutation(n).tolist()) for _ in range(n_samp)]
    return float(np.mean(vals)), float(np.min(vals)), float(np.max(vals))

# All 113 3-bit UC families
max_ratio = -99.0; worst_F3 = None
for mask in range(1, 1 << 8):
    F = [x for x in range(8) if (mask >> x) & 1]
    if len(F) < 2 or not is_uc(F): continue
    av, mn, mx = avg_D_pi(F, 3)
    H = math.log2(len(F))
    if av / H > max_ratio:
        max_ratio = av / H; worst_F3 = (F, av, H, mn, mx)
print(f"  n=3 (ALL 113 UC): max avg_pi(D_pi)/H = {max_ratio:+.6f} | avg={worst_F3[1]:+.6f}, H={worst_F3[2]:.4f}, min={worst_F3[3]:+.6f}, F={worst_F3[0]}", flush=True)

# 4-bit, 5-bit, 6-bit diverse UC families + SA to MAXIMIZE avg_pi(D_pi)/H!
rng = np.random.default_rng(2026)
for n, cnt, ns in [(4, 300, None), (5, 200, 40), (6, 150, 40)]:
    max_r = -99.0; wf = None
    for t in range(cnt):
        k_gen = rng.integers(2, n + 4)
        prob = rng.uniform(0.10, 0.55)
        gens = [0] + [sum((1<<b) for b in range(n) if rng.random() < prob) for _ in range(k_gen)]
        F = closure(gens)
        if len(F) < 2: continue
        av, mn, mx = avg_D_pi(F, n, n_samp=ns)
        H = math.log2(len(F))
        if av / H > max_r:
            max_r = av / H; wf = (len(F), av, H, mn)
    print(f"  n={n} ({cnt} UC): max avg_pi(D_pi)/H = {max_r:+.6f} (|F|={wf[0]}, avg={wf[1]:+.6f}, H={wf[2]:.4f}, min_samp={wf[3]:+.6f})", flush=True)

# Test chain-heavy / low-p_i extreme UC families: e.g. {0} U {x : |x| >= 2} or {0, 1, 11, 111, ...}!
print("\n  Extreme chains & singletons:", flush=True)
for n in [3, 4, 5, 6, 8, 10]:
    # Chain of length n+1: 0, 1, 11, 111, ..., 11..1!
    F_chain = [(1 << k) - 1 for k in range(n + 1)]
    av, mn, mx = avg_D_pi(F_chain, n, n_samp=None if n <= 4 else 100)
    H = math.log2(len(F_chain))
    # Star-like: 0, e_1, e_2, ..., e_k + closure? No, {0, e_1, e_1|e_2, ...} IS chain!
    # "Spoked": {0} U {e_i U {all high}}? Take {0} U {x in {0,1}^n : bit 0 = 1 and |x| >= 2}?
    # Better: {0} U {singletons?} -> power set.
    # Take {0, 100..0, 110..0, 101..0, ...} = {0} U {1} x {0,1}^{n-1}!
    F_heavy0 = [0] + [(1 | (y << 1)) for y in range(1 << (n - 1))]
    av2, mn2, mx2 = avg_D_pi(F_heavy0, n, n_samp=None if n <= 4 else 100)
    H2 = math.log2(len(F_heavy0))
    print(f"    n={n:2d} | Chain (|F|={len(F_chain):2d}): avgD/H={av/H:+.6f}, minD={mn:+.6f} | {{0}}U({{1}}xCube) (|F|={len(F_heavy0):4d}): avgD/H={av2/H2:+.6f}, minD={mn2:+.6f}", flush=True)
