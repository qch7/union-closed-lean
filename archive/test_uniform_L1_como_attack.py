import math, numpy as np, torch

def h_s(x):
    if x <= 1e-15 or x >= 1.0 - 1e-15: return 0.0
    return -x * math.log2(x) - (1.0 - x) * math.log2(1.0 - x)

def check_L1_como_batch(mu, n):
    """Exact check of C(mu_{s0}, mu_{s1}) <= H(mu_{s1}) for all active nodes (k, s)."""
    B = mu.shape[0]
    N = 1 << n
    C = torch.zeros((B, N, N), dtype=torch.float64)
    max_viol = torch.full((B,), -1e9, dtype=torch.float64)
    ms = [None] * (n + 1)
    ms[n] = mu
    for k in range(n - 1, -1, -1):
        ms[k] = ms[k + 1].view(B, 1 << k, 2).sum(dim=2)

    for k in range(n - 1, -1, -1):
        K = 1 << k
        m0 = ms[k + 1].view(B, K, 2)[:, :, 0]
        m1 = ms[k + 1].view(B, K, 2)[:, :, 1]
        active = (m0 > 1e-12) & (m1 > 1e-12)
        idx0 = torch.arange(0, 2 * K, 2)
        idx1 = torch.arange(1, 2 * K, 2)
        C_s0_s1 = C[:, idx0, idx1]
        H_s1 = C[:, idx1, idx1]
        viol_k = torch.where(active, C_s0_s1 - H_s1, torch.full_like(C_s0_s1, -1e9))
        max_viol = torch.maximum(max_viol, viol_k.max(dim=1).values)

        if k > 0:
            mk = ms[k]
            q = torch.where(mk > 1e-15, m1 / torch.where(mk > 1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
            x = q[:, :, None].expand(B, K, K)
            y = q[:, None, :].expand(B, K, K)
            mx = torch.maximum(x, y)
            mn = torch.minimum(x, y)
            a00 = 1.0 - mx
            a01 = torch.clamp(y - x, min=0.0)
            a10 = torch.clamp(x - y, min=0.0)
            a11 = mn
            xc = torch.clamp(mx, 1e-12, 1.0 - 1e-12)
            hb = torch.where((mx < 1e-12) | (mx > 1.0 - 1e-12), torch.zeros_like(mx), -xc*torch.log2(xc) - (1-xc)*torch.log2(1-xc))
            C4 = C.view(B, K, 2, K, 2)
            C = hb + a00*C4[:, :, 0, :, 0] + a01*C4[:, :, 0, :, 1] + a10*C4[:, :, 1, :, 0] + a11*C4[:, :, 1, :, 1]
    return max_viol

# 0. Sanity check: verify ALL union-closed families of n=3 have viol <= 0!
def is_uc(mask, N):
    elems = [u for u in range(N) if (mask >> u) & 1]
    for a in elems:
        for b in elems:
            if not ((mask >> (a | b)) & 1):
                return False
    return True

uc3 = []
for mask in range(1, 256):
    if bin(mask).count('1') >= 2 and is_uc(mask, 8):
        v = torch.tensor([(mask >> u) & 1 for u in range(8)], dtype=torch.float64)
        uc3.append(v / v.sum())
uc3 = torch.stack(uc3)
v_uc3 = check_L1_como_batch(uc3, 3)
print(f"Sanity check n=3 UC families ({len(uc3)}): max viol = {v_uc3.max().item():.2e} (must be <= 0)")

# 1. CRITICAL TEST: Can we UNIFORMIZE the Checkpoint-5 non-uniform (L1-como) extremizer?!
#    Remember: on m=3, leaf0 = {000, 011, 101, 110, 111} (size 5, p=(0.6,0.6,0.6)!)
#    and leaf1 = {000, 010, 100, 111} (size 4, p=(0.5,0.5,0.25)?? wait check!)
#    Let's test EVERY 2-leaf uniformizable pair (S0, S1) of subsets of {0,1}^3!
#    Wait: suppose we put a prefix X in {0,1}^K before the 3-bit block Y in {0,1}^3,
#    so S = (X0 x S0) u (X1 x S1) where X0, X1 are disjoint and |X0|*|S0| / |S| = 1-lam, |X1|*|S1| / |S| = lam!
#    HOLD ON! Look at what Uniform (L1-como) requires AT THE SPLIT BETWEEN X0 and X1!
#    At the node s where X splits into s0 (going to X0 x S0) and s1 (going to X1 x S1):
#      C(mu_{s0}, mu_{s1}) <= H(mu_{s1})!!
#    Wait: on the suffix S0 vs S1, C(Unif(S0), Unif(S1)) <= H(Unif(S1)) = log2(|S1|)
#    is ALREADY a sufficient condition if X0, X1 have equal remaining entropy (e.g. 1-bit prefix: X0={0}, X1={1}, then lam = |S1|/(|S0|+|S1|))!
#    WAIT A SECOND!! What if we duplicate S0 by A copies and S1 by B copies using extra suffix bits (say {0,1}^a vs {0,1}^b, or Bin(L, 1/2))?
#    Wait: if S0 has extra suffix bits {0,1}^a (size 2^a) and S1 has {0,1}^b (size 2^b) with a > b:
#      Then on those extra bits, S0 has 1/2 and S1 has 0 on the extra (a-b) bits!
#      SO C(S0_ext, S1_ext) = C(S0, S1) + a, while H(S1_ext) = H(S1) + b!!
#      Then C(S0_ext, S1_ext) - H(S1_ext) = C(S0, S1) - H(S1) + (a - b)!!
#      OH!! WAIT A SECOND!!
#      IF YOU MAKE S0 BIGGER THAN S1 BY ADDING (a - b) EXTRA BITS TO S0, YOU **PENALIZE** C(S0, S1) - H(S1) BY +(a - b) = +log2((1-lam)/lam)!!
#      WHAT IF YOU MAKE S1 BIGGER THAN S0 (b > a)?
#      Then on those (b - a) bits, S0 has 0 and S1 has 1/2:
#      C(S0_ext, S1_ext) = C(S0, S1) + b, and H(S1_ext) = H(S1) + b!
#      SO THE +b CANCELS!! Wait: what if b > a? Then lam = |S1_ext| / (|S0_ext| + |S1_ext|) > 1/2 if |S1| >= |S0|!
#      WAIT A SECOND!! WHAT IF WE PUT THE EXTRA BITS **IN THE PREFIX** (like X0 = {0^a}, X1 = {0,1}^b)?!
#      Check! Let's test ALL possible 2-leaf uniform subsets S = (X0 x S0) u (X1 x S1) AND direct n=5, n=6 search!

print("\n=== TEST 1: All pairs (S0, S1) of subsets of {0,1}^3 with C(S0, S1) <= H(S1) and S0, S1 each satisfying L1-como ===")
# First find all subsets of {0,1}^3 satisfying L1-como:
masks3 = torch.arange(1, 256, dtype=torch.int64)
bits3 = ((masks3[:, None] >> torch.arange(8)[None, :]) & 1).to(torch.float64)
mu3 = bits3 / bits3.sum(dim=1, keepdim=True)
v3 = check_L1_como_batch(mu3, 3)
good3 = torch.where(v3 <= 1e-9)[0]
print(f"Subsets of {{0,1}}^3 satisfying Uniform (L1-como): {len(good3)} / 255")

# Compute C(mu_i, mu_j) for all pairs i, j in good3!
def C_pair(mu_a, mu_b, n):
    # single pair exact C(mu_a, mu_b)
    N = 1 << n
    C = np.zeros((N, N), dtype=np.float64)
    ma = [None]*(n+1); mb = [None]*(n+1)
    ma[n] = mu_a; mb[n] = mu_b
    for k in range(n-1, -1, -1):
        ma[k] = ma[k+1].reshape(1<<k, 2).sum(axis=1)
        mb[k] = mb[k+1].reshape(1<<k, 2).sum(axis=1)
    for k in range(n-1, -1, -1):
        K = 1 << k
        qa = np.where(ma[k]>1e-15, ma[k+1].reshape(K,2)[:,1]/np.where(ma[k]>1e-15, ma[k], 1.0), 0.0)
        qb = np.where(mb[k]>1e-15, mb[k+1].reshape(K,2)[:,1]/np.where(mb[k]>1e-15, mb[k], 1.0), 0.0)
        Cn = np.zeros((K, K), dtype=np.float64)
        for s in range(K):
            x = qa[s]
            for t in range(K):
                y = qb[t]
                mx = max(x, y); mn = min(x, y)
                Cn[s, t] = h_s(mx) + (1-mx)*C[2*s, 2*t] + max(0.0, y-x)*C[2*s, 2*t+1] + max(0.0, x-y)*C[2*s+1, 2*t] + mn*C[2*s+1, 2*t+1]
        C = Cn
    return C[0, 0]

idx3 = np.arange(8)
bmat3 = np.stack([((idx3 >> (2 - k)) & 1).astype(np.float64) for k in range(3)], axis=1)
good_mus = [mu3[i].numpy() for i in good3]
good_Hs = [math.log2(int(bits3[i].sum().item())) for i in good3]
good_ps = [m @ bmat3 for m in good_mus]
good_sizes = [int(bits3[i].sum().item()) for i in good3]

# Check 1-bit prefix: S = ({0} x S0) u ({1} x S1), exact uniform => lam = |S1| / (|S0| + |S1|)
# Condition: C(S0, S1) <= H(S1)
best_1bit = 1.0; best_1bit_cfg = None
# Also check arbitrary lam (if we could uniformize without penalty, i.e., if C(S0,S1) <= H(S1) AND we test what slack is needed!)
best_free_lam = 1.0; best_free_cfg = None
best_pen_lam = 1.0; best_pen_cfg = None # with exact uniformization penalty: if 1-lam > lam*|S0|/|S1|, need a-b = log2((1-lam)*|S1|/(lam*|S0|)) extra bits on S0 => C(S0,S1) + max(0, log2((1-lam)|S1|/(lam|S0|))) <= H(S1)!
# WAIT A SECOND! Look at that condition:
#   C(S0, S1) + log2((1-lam)/lam) + H(S1) - H(S0) <= H(S1)  <==>  C(S0, S1) - H(S0) <= log2(lam/(1-lam))!
#   Wait: if we add extra bits to S0 so that |S0_ext|/|S1_ext| = (1-lam)/lam:
#     If extra bits are {0,1}^d on S0 and 0^d on S1: C_ext - H1_ext = C(S0,S1) + d - H(S1) = C(S0,S1) - H(S0) + log2((1-lam)/lam) <= 0!
#     Wait: d = log2((1-lam)/lam) + H(S1) - H(S0) >= 0!
#     If extra bits are 1^d on S0? No, marginal too big!
#     If extra bits are Bin(L, 1/2) on S1 and 0^L on S0 (so d < 0, i.e., |S1_ext| > |S0_ext|): lam > 1/2!
for i in range(len(good3)):
    for j in range(len(good3)):
        Cij = C_pair(good_mus[i], good_mus[j], 3)
        if Cij <= good_Hs[j] + 1e-9:
            # 1-bit exact uniform (no extra bits):
            lam_ex = good_sizes[j] / (good_sizes[i] + good_sizes[j])
            mp_ex = max(lam_ex, float(np.max((1 - lam_ex)*good_ps[i] + lam_ex*good_ps[j])))
            if mp_ex < best_1bit:
                best_1bit = mp_ex; best_1bit_cfg = (i, j, lam_ex, Cij, good_Hs[j])
            # Free lam (pure non-uniform C(S0,S1) <= H(S1), ignoring lam penalty):
            for lam in np.linspace(0.01, 0.499, 100):
                mp = max(lam, float(np.max((1 - lam)*good_ps[i] + lam*good_ps[j])))
                if mp < best_free_lam:
                    best_free_lam = mp; best_free_cfg = (i, j, lam, Cij, good_Hs[j])
                # With uniform suffix bits on S0 (0^d on S1):
                d = math.log2((1-lam)/lam) + good_Hs[j] - good_Hs[i]
                if d >= 0 and Cij + d <= good_Hs[j] + 1e-9:
                    if mp < best_pen_lam:
                        best_pen_lam = mp; best_pen_cfg = (i, j, lam, Cij, good_Hs[i], good_Hs[j], d)

print(f"  1-bit exact uniform (n=4): min max_p = {best_1bit:.6f}, cfg={best_1bit_cfg}")
print(f"  Uniformized with suffix bits on S0: min max_p = {best_pen_lam:.6f}, cfg={best_pen_cfg}")
print(f"  Free-lam (C(S0,S1)<=H(S1) ONLY, ignoring H0-H1=log((1-lam)/lam)): min max_p = {best_free_lam:.6f}")
if best_free_cfg:
    i, j, lam, Cij, Hj = best_free_cfg
    s0 = [bin(u)[2:].zfill(3) for u in range(8) if good_mus[i][u] > 1e-6]
    s1 = [bin(u)[2:].zfill(3) for u in range(8) if good_mus[j][u] > 1e-6]
    print(f"    free-lam S0={s0} (H={good_Hs[i]:.4f}, p={np.round(good_ps[i],3)}), S1={s1} (H={Hj:.4f}, p={np.round(good_ps[j],3)}), lam={lam:.4f}, C={Cij:.4f}")

# 2. AGGRESSIVE SIMULATED ANNEALING / LOCAL SEARCH ON n = 5 AND n = 6 FOR UNIFORM (L1-como)!
print("\n=== TEST 2: Simulated Annealing / Local Search for Uniform (L1-como) on n = 5 and n = 6 ===", flush=True)
for n in [5, 6]:
    N = 1 << n
    idx_a = np.arange(N)
    bmat = np.stack([((idx_a >> (n - 1 - k)) & 1).astype(np.float64) for k in range(n)], axis=1)
    rng = np.random.default_rng(2026 + n)
    best_mp = 1.0; best_S = None
    best_near = (1e9, 1.0, None)
    # Run 30 restarts of greedy/SA minimizing viol + penalty*(max_p - 0.45)+
    for trial in range(30):
        # Start from random subset biased toward low weight or a union-closed family
        if trial < 15:
            probs = np.array([0.8 if bin(u).count('1') <= n//2 else 0.15 for u in range(N)])
            S = (rng.random(N) < probs).astype(np.int64)
            if S.sum() < 2: S[0] = 1; S[1] = 1
        else:
            # Start from random small union-closed family (union-close 3-4 generators)
            gens = rng.choice(N, size=rng.integers(2, 5), replace=False)
            S = np.zeros(N, dtype=np.int64)
            S[0] = 1
            for g in gens:
                cur = np.where(S == 1)[0]
                S[g] = 1
                for c in cur: S[c | g] = 1
        for step in range(40):
            # Evaluate all 1-bit flip neighbors in one batch!
            nbrs = np.repeat(S[None, :], N + 1, axis=0)
            for u in range(N):
                nbrs[u + 1, u] ^= 1
            sizes = nbrs.sum(axis=1)
            valid = sizes >= 2
            nbrs = nbrs[valid]; sizes = sizes[valid]
            mu_b = torch.tensor(nbrs / sizes[:, None], dtype=torch.float64)
            viols = check_L1_como_batch(mu_b, n).numpy()
            mps = (nbrs / sizes[:, None] @ bmat).max(axis=1)
            # Check feasible!
            feas = viols <= 1e-9
            if np.any(feas):
                f_mps = np.where(feas, mps, 9.0)
                bi = int(np.argmin(f_mps))
                if f_mps[bi] < best_mp:
                    best_mp = float(f_mps[bi]); best_S = nbrs[bi].copy()
            # Score: strongly prioritize reducing viol to 0, then reducing max_p!
            scores = np.maximum(0.0, viols) * 20.0 + mps
            # Add tiny noise for exploration in first half
            if step < 25:
                scores = scores + rng.normal(0, 0.02 * (1 - step/25), size=len(scores))
            pick = int(np.argmin(scores))
            if pick == 0 and step >= 25:
                break
            S = nbrs[pick]
            if viols[pick] < best_near[0] and mps[pick] < 0.50:
                best_near = (float(viols[pick]), float(mps[pick]), S.copy())
    print(f"  n={n}: best feasible max_p = {best_mp:.6f} (|S|={None if best_S is None else int(best_S.sum())}), best near-feasible (max_p<0.5): viol={best_near[0]:.6f}, max_p={best_near[1]:.6f}", flush=True)
    if best_S is not None and best_mp < 0.50:
        supp = [bin(u)[2:].zfill(n) for u in range(N) if best_S[u]]
        ps = (best_S / best_S.sum()) @ bmat
        print(f"    FOUND < 0.50!! p={np.round(ps,4)}, supp={supp}", flush=True)
