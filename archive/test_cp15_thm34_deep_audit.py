import math, itertools, numpy as np, torch

torch.set_num_threads(4)

def h_np(x):
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc))

def D_np(x):
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return xc * (1.0 - xc) * np.log2((1.0 - xc) / xc)

def closure(gens):
    S = set(gens)
    while True:
        new = set(S)
        lst = list(S)
        for a in lst:
            for b in lst:
                new.add(a | b)
        if len(new) == len(S):
            return sorted(S)
        S = new

def compute_Delta_all_k(P, n):
    # P: 1D numpy array of length 2^n
    cond_p = []; pref_p = []
    for k in range(n):
        m = 1 << k
        pr = P.reshape(1 << (n - 1 - k), 2, m).sum(axis=0)
        p0, p1 = pr[0], pr[1]
        tot = p0 + p1
        pref_p.append(tot)
        cond_p.append(np.where(tot > 0, p1 / np.maximum(tot, 1e-30), 0.0))
    deltas = np.zeros(n, dtype=np.float64)
    for k in range(n):
        m = 1 << k
        dk = float(np.sum(pref_p[k] * D_np(cond_p[k])))
        if k < n - 1:
            w_init = pref_p[k] * cond_p[k] * (1.0 - cond_p[k])
            Jk = np.zeros((2*m, 2*m))
            idx = np.arange(m)
            Jk[idx, m + idx] = w_init
            Jk[m + idx, idx] = w_init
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

# ==============================================================================
# TEST 1: VERIFY THEOREM 34 ON 600 DIVERSE 4-BIT, 5-BIT, 6-BIT UC FAMILIES!
# ==============================================================================
print("=== TEST 1: VERIFY THEOREM 34 ON DIVERSE 4,5,6-BIT UC FAMILIES ===", flush=True)
rng = np.random.default_rng(777)
for n, cnt in [(4, 300), (5, 200), (6, 100)]:
    max_dk = -99.0; viols = 0
    for t in range(cnt):
        k_gen = rng.integers(2, n + 4)
        prob = rng.uniform(0.15, 0.55)
        gens = [0] if rng.random() < 0.7 else []
        for _ in range(k_gen):
            x = 0
            for b in range(n):
                if rng.random() < prob: x |= (1 << b)
            gens.append(x)
        F = closure(gens)
        if len(F) < 2: continue
        P = np.zeros(1 << n)
        for x in F: P[x] = 1.0 / len(F)
        d = compute_Delta_all_k(P, n)
        md = float(np.max(d))
        if md > max_dk: max_dk = md
        if md > 1e-10: viols += 1
    print(f"  n={n} ({cnt} UC families): viols = {viols}/{cnt} | max Delta_k = {max_dk:+.12f}", flush=True)

# ==============================================================================
# TEST 2: INSPECT THE K=2 TREE WITNESS (0.459951) & CHECK ON FINITE m=1,2,3,5,10!
# ==============================================================================
print("\n=== TEST 2: INSPECT K=2 TREE WITNESS FOR THEOREM 34 + JAW 1 ===", flush=True)
def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(xc * torch.log2(xc) + (1.0 - xc) * torch.log2(1.0 - xc))
def D_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return xc * (1.0 - xc) * torch.log2((1.0 - xc) / xc)

K = 2; M = 4
bits = torch.tensor([[(x >> b) & 1 for b in range(K)] for x in range(M)], dtype=torch.float64)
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
    hq = h_t(q); H_bot = (lam * hq).sum(dim=1)
    cond_p = []; pref_p = []
    for k in range(K):
        m = 1 << k
        pr = lam.view(B, 1 << (K - 1 - k), 2, m).sum(dim=1)
        p0 = pr[:, 0, :]; p1 = pr[:, 1, :]
        tot = p0 + p1; pref_p.append(tot)
        cond_p.append(p1 / torch.clamp(tot, min=1e-15))
    viol = torch.zeros(B, dtype=torch.float64)
    x = q.unsqueeze(2); y = q.unsqueeze(1)
    W_ind = lam.unsqueeze(2) * lam.unsqueeze(1)
    viol = viol + torch.relu((W_ind * h_t(x + y - x * y)).sum(dim=(1, 2)) - H_bot)
    viol = viol + torch.relu((lam * D_t(q)).sum(dim=1))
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
    loss = (obj_p + 60.0 * viol + 5.0 * torch.relu(0.05 - H_bot)).sum()
    loss.backward(); opt.step()
    if step == 799:
        with torch.no_grad():
            ok = (viol < 1e-5) & (H_bot > 0.05)
            cand = torch.where(ok, obj_p, torch.full_like(obj_p, 9.0))
            bi = int(torch.argmin(cand).item())
            best_p = cand[bi].item()
            wit = (lam[bi].numpy().copy(), q[bi].numpy().copy())

lam_w, q_w = wit
print(f"  K=2 witness (p_max={best_p:.6f}):")
for s in range(4):
    print(f"    leaf {s:02b}: lam={lam_w[s]:.5f}, q={q_w[s]:.5f}, h(q)={h_np(q_w[s]):.5f}, D(q)={D_np(q_w[s]):+.5f}")
print(f"    p_top = ({lam_w[1]+lam_w[3]:.5f}, {lam_w[2]+lam_w[3]:.5f}), p_bot = {np.sum(lam_w*q_w):.5f}")

# Check finite m=1, 2, 3, 4 (n = 2+m) with this exact 2-level tree!
for m_suf in [1, 2, 3, 4]:
    n = 2 + m_suf
    P = np.zeros(1 << n)
    for x in range(1 << n):
        s = x & 3
        suf = x >> 2
        ones = suf.bit_count()
        P[x] = lam_w[s] * (q_w[s] ** ones) * ((1.0 - q_w[s]) ** (m_suf - ones))
    d = compute_Delta_all_k(P, n)
    print(f"    Finite n=2+{m_suf}={n}: Delta_k = {[round(float(v), 5) for v in d]} (max={np.max(d):+.5f})")

# NOW CHECK REVERSED PERMUTATION (suffix bits FIRST, top 2 bits LAST) on n=2+4=6!
n = 6; m_suf = 4
P_rev = np.zeros(1 << n)
for x in range(1 << n):
    suf = x & ((1 << m_suf) - 1)
    s = x >> m_suf
    ones = suf.bit_count()
    P_rev[x] = lam_w[s] * (q_w[s] ** ones) * ((1.0 - q_w[s]) ** (m_suf - ones))
d_rev = compute_Delta_all_k(P_rev, n)
print(f"    REVERSED perm (suffix first, top last) n=6: Delta_k = {[round(float(v), 5) for v in d_rev]} (max={np.max(d_rev):+.5f})")

# ==============================================================================
# TEST 3: EXHAUSTIVE/SA SEARCH OVER UNIFORM SUBSETS OF {0,1}^5 (NON-UC ALLOWED!)
#         WITH p_max < 0.500 TO TRY TO BREAK THEOREM 34 ALONE!
# ==============================================================================
print("\n=== TEST 3: TRY TO FIND ANY UNIFORM SUBSET F <= {0,1}^5 WITH p_max < 0.5 SATISFYING THM 34! ===", flush=True)
n = 5
found = 0
min_max_dk = 99.0; best_F5 = None; best_p5 = 1.0
for trial in range(5000):
    sz = int(rng.integers(3, 18))
    # Bias toward low-weight elements so p_max < 0.5
    weights = np.array([0.45 ** x.bit_count() for x in range(1 << n)], dtype=np.float64)
    weights /= weights.sum()
    F = sorted(rng.choice(1 << n, size=sz, replace=False, p=weights).tolist())
    pmax = max(sum((x >> b) & 1 for x in F) / len(F) for b in range(n))
    if pmax >= 0.5: continue
    P = np.zeros(1 << n)
    for x in F: P[x] = 1.0 / len(F)
    d = compute_Delta_all_k(P, n)
    md = float(np.max(d))
    if md < min_max_dk:
        min_max_dk = md; best_F5 = F; best_p5 = pmax
    if md <= 1e-10:
        found += 1
print(f"  5000 random low-weight subsets of {{0,1}}^5 (p_max < 0.5): found {found} satisfying Thm 34! min max(Delta_k) = {min_max_dk:+.6f} (p={best_p5:.4f})")

# Now do Simulated Annealing specifically minimizing max(Delta_k) over uniform subsets of {0,1}^5 with p_max < 0.5!
best_sa_dk = 99.0; best_sa_F = None; best_sa_p = 1.0
for restart in range(60):
    # Start from a random p_max < 0.5 subset
    while True:
        sz = int(rng.integers(3, 16))
        weights = np.array([0.45 ** x.bit_count() for x in range(1 << n)], dtype=np.float64)
        weights /= weights.sum()
        F = set(rng.choice(1 << n, size=sz, replace=False, p=weights).tolist())
        pmax = max(sum((x >> b) & 1 for x in F) / len(F) for b in range(n))
        if pmax < 0.5: break
    P = np.zeros(1 << n)
    for x in F: P[x] = 1.0 / len(F)
    cur = float(np.max(compute_Delta_all_k(P, n)))
    for it in range(150):
        F2 = set(F)
        x = int(rng.integers(0, 1 << n))
        if x in F2 and len(F2) > 3: F2.remove(x)
        else: F2.add(x)
        pmax2 = max(sum((y >> b) & 1 for y in F2) / len(F2) for b in range(n))
        if pmax2 >= 0.5: continue
        P2 = np.zeros(1 << n)
        for y in F2: P2[y] = 1.0 / len(F2)
        v2 = float(np.max(compute_Delta_all_k(P2, n)))
        if v2 <= cur or rng.random() < 0.05:
            F = F2; cur = v2; pmax = pmax2
            if cur < best_sa_dk:
                best_sa_dk = cur; best_sa_F = sorted(F); best_sa_p = pmax
print(f"  SA (9000 steps) on {{0,1}}^5 uniform with p_max < 0.5: MIN max(Delta_k) = {best_sa_dk:+.8f} (p={best_sa_p:.4f}, |F|={len(best_sa_F)}, F={best_sa_F})")
