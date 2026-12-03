import math, numpy as np, torch

def h_s(x):
    if x <= 1e-15 or x >= 1.0 - 1e-15: return 0.0
    return -x * math.log2(x) - (1.0 - x) * math.log2(1.0 - x)

def C_pair_fast(mu_a, mu_b, n):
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
        x = qa[:, None]
        y = qb[None, :]
        mx = np.maximum(x, y)
        mn = np.minimum(x, y)
        xc = np.clip(mx, 1e-12, 1.0 - 1e-12)
        hb = np.where((mx < 1e-12) | (mx > 1.0 - 1e-12), 0.0, -xc*np.log2(xc) - (1-xc)*np.log2(1-xc))
        C4 = C.reshape(K, 2, K, 2)
        C = hb + (1-mx)*C4[:,0,:,0] + np.maximum(0.0, y-x)*C4[:,0,:,1] + np.maximum(0.0, x-y)*C4[:,1,:,0] + mn*C4[:,1,:,1]
    return float(C[0, 0])

# ATTACK A: Take TWO actual Union-Closed families (or Uniform L1-como sets) on {0,1}^4,
# form S = ({0} x S0) u ({1} x S1) on {0,1}^5!
# Wait: also allow MULTIPLE independent copies: S = ({0} x S0^M) u ({1} x S1^M)!
# Notice! For S = ({0} x S0^M) u ({1} x S1^M):
#   - Uniformity gives lam = |S1|^M / (|S0|^M + |S1|^M)!
#   - If |S0| == |S1|, then lam = 1/2 (gives max_p >= 1/2 from bit 0!).
#   - If |S0| > |S1| and M -> inf, then lam -> 0, so max_p -> max_p(S0) >= 1/2!!
#   - WAIT A SECOND!! WHAT IF |S0| > |S1| AND M = 1 (or finite M so lam in (0, 1/2))?!
#   LET'S CHECK ALL PAIRS OF UNION-CLOSED FAMILIES ON n = 4 (and random Uniform L1-como on n = 4) FOR M = 1, 2, 3!
print("=== ATTACK A: S = ({0} x S0) u ({1} x S1) on n=5 from 4-bit UC families ===", flush=True)

# Generate a large diverse set of UC families on {0,1}^4 (and ALL 1-bit + 2-bit + 3-bit + 4-bit UC families!)
# Actually, let's generate all UC families of n=4? Wait: there are ~22,000 UC families on n=4 (or ~1000 up to sym)!
# Better: generate 1500 diverse UC families on n=4 (especially low-marginal ones, 2-generator, 3-generator, 4-generator, upsets, threshold-layers, etc.)
rng = np.random.default_rng(7)
N = 16
idx4 = np.arange(N)
bmat4 = np.stack([((idx4 >> (3 - k)) & 1).astype(np.float64) for k in range(4)], axis=1)

uc_set = set()
# All upsets of subsets of size 1..4 + random closures
for _ in range(15000):
    k = rng.integers(1, 7)
    gens = rng.choice(N, size=k, replace=False)
    mask = 0
    if rng.random() < 0.7:
        mask |= 1 # include 0000
    for g in gens:
        cur = [u for u in range(N) if (mask >> u) & 1]
        mask |= (1 << g)
        for c in cur:
            mask |= (1 << (c | g))
    if bin(mask).count('1') >= 2:
        uc_set.add(mask)

uc_list = list(uc_set)
print(f"Collected {len(uc_list)} distinct 4-bit UC families", flush=True)

# Compute their marginals, sizes, distributions; prioritize those with low max_p or low coordinate marginals!
mus = []; ps = []; szs = []; Hs = []
for m in uc_list:
    v = np.array([(m >> u) & 1 for u in range(N)], dtype=np.float64)
    sz = int(v.sum())
    mu = v / sz
    mus.append(mu); ps.append(mu @ bmat4); szs.append(sz); Hs.append(math.log2(sz))

# Filter to interesting candidates (e.g. max_p <= 0.65, or min_p <= 0.4)
# Actually let's sort by max_p and take top 400 lowest max_p + 200 lowest min_p!
order_max = np.argsort([p.max() for p in ps])
order_min = np.argsort([p.min() for p in ps])
sel = list(dict.fromkeys(list(order_max[:350]) + list(order_min[:250])))
print(f"Testing {len(sel)} x {len(sel)} pairs of 4-bit UC families...", flush=True)

best_mp = 1.0; best_info = None
for ii, i in enumerate(sel):
    sz0 = szs[i]; p0 = ps[i]; mu0 = mus[i]
    for j in sel:
        sz1 = szs[j]
        if sz1 >= sz0: continue # need lam = sz1/(sz0+sz1) < 0.5!
        lam = sz1 / (sz0 + sz1)
        mp = max(lam, float(np.max((1 - lam)*p0 + lam*ps[j])))
        if mp >= best_mp: continue
        Cij = C_pair_fast(mu0, mus[j], 4)
        if Cij <= Hs[j] + 1e-9:
            best_mp = mp
            best_info = (uc_list[i], uc_list[j], sz0, sz1, lam, Cij, Hs[j], p0, ps[j])

print(f"Best 2-UC-branch n=5 uniform (L1-como): max_p = {best_mp:.6f}", flush=True)
if best_info:
    m0, m1, sz0, sz1, lam, Cij, Hj, p0, p1 = best_info
    s0 = [bin(u)[2:].zfill(4) for u in range(N) if (m0>>u)&1]
    s1 = [bin(u)[2:].zfill(4) for u in range(N) if (m1>>u)&1]
    print(f"  sz0={sz0}, sz1={sz1}, lam={lam:.4f}, C={Cij:.4f} <= H1={Hj:.4f}")
    print(f"  p0={np.round(p0,4)}, p1={np.round(p1,4)}, p_mix={np.round((1-lam)*p0+lam*p1,4)}")
    print(f"  S0={s0}\n  S1={s1}")

# ATTACK B: WAIT A SECOND!! What if we mix TWO LARGE BLOCKS of EQUAL SIZE OR DIFFERENT SIZE using a D-BIT PREFIX?!
# Specifically: suppose we have a uniform subset S = (X0 x S0) u (X1 x S1) where:
#   - X0 and X1 are subsets of {0,1}^D (disjoint!)
#   - S0 = A0^M and S1 = A1^M (M-th tensor power of two m-bit sets!)
#   - For S to be UNIFORM with branch weights (1-lam, lam), we need:
#       |X0| * |A0|^M / (|X1| * |A1|^M) = (1 - lam) / lam
#   - WAIT A SECOND!! What if |A0| == |A1| (EQUAL ENTROPY!!)?!
#     Then |X0| / |X1| = (1 - lam) / lam!
#     For example, X0 = {00, 01, 10} (size 3) and X1 = {11} (size 1) => lam = 1/4!
#     WAIT A SECOND!! STOP EVERYTHING!!
#     CHECK X0 = {00, 01, 10}, X1 = {11}!!
#     On X = {00, 01, 10, 11}, X itself IS {0,1}^2 (marginal 1/2 on prefix bits)!
#     What if X is a UNION-CLOSED prefix with marginals 1/2? Wait: then prefix bits have marginal 1/2!
#     What if X has marginals < 1/2 (like X0 = {000, 001, 010, 100} and X1 = {111})?!
#       Check X = {000, 001, 010, 100, 111} (size 5, marginals 0.4, 0.4, 0.4)!!
#       AT PREFIX BIT 1:
#         X_{0} = {00, 01, 10} (all go to S0!)
#         X_{1} = {00 (goes to S0!), 11 (goes to S1!)}!
#       **OH!! MY!! GOD!! STOP EVERYTHING!! TEST THAT EXACT CONSTRUCTION RIGHT NOW!!**
#       Let X_0 = {000, 001, 010, 100} (goes to A0^M) and X_1 = {111} (goes to A1^M)!!
#       NO WAIT: in X_{1}, {00} goes to A0^M and {11} goes to A1^M!
#       At bit 1:
#         Branch 0 has X_{0} = {00, 01, 10} (size 3, ALL have suffix A0^M)!
#         Branch 1 has X_{1} = {00 -> A0^M, 11 -> A1^M} (size 2)!
#       What is C(Branch 0, Branch 1) when |A0| = |A1|?!
#       At bit 2: Branch 0 has q_2 = 1/3, Branch 1 has q_2 = 1/2!
#         Comonotonic coupling on bit 2:
#           prob 1/2: (0, 0) -> bit 3: Branch 0 has q_3 = 1/2 (both A0), Branch 1 has q_3 = 0 (A0) -> suffix (A0, A0) -> H(A0)!
#           prob 1/6: (0, 1) -> suffix (A0, A1) -> C(A0, A1)!
#           prob 1/3: (1, 1) -> suffix (A0, A1) -> C(A0, A1)!
#       SO IF C(A0, A1) < H(A1) = H(A0) BY EVEN AN EPSILON, THEN:
#         C(Branch 0, Branch 1) = O(1) + (1/2)*M*H(A0) + (1/2)*M*C(A0, A1)
#                               = M*H(A1) - (1/2)*M*(H(A1) - C(A0, A1)) + O(1)  <<<  M*H(A1) + 1 = H(Branch 1)!!
#       **OH!! MY!! GOD!! STOP EVERYTHING!! I JUST FOUND A POTENTIAL KILLER ATTACK ON UNIFORM (L1-como)!!**
#       TEST THIS RIGHT THIS SECOND!!
print("\n=== ATTACK B: Prefix X (low marginal!) + Equal-Size Suffixes A0^M, A1^M with C(A0, A1) < H(A1) ===", flush=True)
# Check ALL pairs (A0, A1) of 3-bit and 4-bit Uniform (L1-como) sets with |A0| == |A1| AND C(A0, A1) < H(A1)!
# First on m = 3:
masks3 = torch.arange(1, 256, dtype=torch.int64)
bits3 = ((masks3[:, None] >> torch.arange(8)[None, :]) & 1).to(torch.float64)
mu3 = bits3 / bits3.sum(dim=1, keepdim=True)
# Quick L1-como check on m = 3:
def check_L1_single(mu, n):
    N = 1 << n
    C = np.zeros((N, N), dtype=np.float64)
    ms = [None]*(n+1); ms[n] = mu
    for k in range(n-1, -1, -1): ms[k] = ms[k+1].reshape(1<<k, 2).sum(axis=1)
    mv = -1e9
    for k in range(n-1, -1, -1):
        K = 1 << k
        m0 = ms[k+1].reshape(K, 2)[:, 0]; m1 = ms[k+1].reshape(K, 2)[:, 1]
        for s in range(K):
            if m0[s] > 1e-12 and m1[s] > 1e-12:
                mv = max(mv, C[2*s, 2*s+1] - C[2*s+1, 2*s+1])
        if k > 0:
            q = np.where(ms[k]>1e-15, m1/np.where(ms[k]>1e-15, ms[k], 1.0), 0.0)
            x = q[:, None]; y = q[None, :]
            mx = np.maximum(x, y); mn = np.minimum(x, y)
            xc = np.clip(mx, 1e-12, 1-1e-12)
            hb = np.where((mx<1e-12)|(mx>1-1e-12), 0.0, -xc*np.log2(xc)-(1-xc)*np.log2(1-xc))
            C4 = C.reshape(K, 2, K, 2)
            C = hb + (1-mx)*C4[:,0,:,0] + np.maximum(0.0, y-x)*C4[:,0,:,1] + np.maximum(0.0, x-y)*C4[:,1,:,0] + mn*C4[:,1,:,1]
    return mv

good3 = []
idx3 = np.arange(8); bmat3 = np.stack([((idx3>>(2-k))&1).astype(np.float64) for k in range(3)], axis=1)
for mask in range(1, 256):
    sz = bin(mask).count('1')
    if sz < 2: continue
    mu = np.array([(mask>>u)&1 for u in range(8)], dtype=np.float64) / sz
    if check_L1_single(mu, 3) <= 1e-9:
        good3.append((mask, sz, mu, mu @ bmat3, math.log2(sz)))

print(f"Found {len(good3)} 3-bit Uniform L1-como sets. Checking equal-size pairs (|A0|==|A1|) with C(A0,A1) < H(A1):")
best_eq3 = 1.0; best_eq3_cfg = None
for a0 in good3:
    for a1 in good3:
        if a0[1] != a1[1]: continue
        C01 = C_pair_fast(a0[2], a1[2], 3)
        if C01 < a1[4] - 1e-6:
            # With prefix X0 (weight 1-lam) -> A0^M, X1 (weight lam) -> A1^M (e.g. X = {000,001,010,100} u {111} has lam=0.2, p_pref=0.4! Or general lam in (0, 0.5)!):
            # What is the min max_p over lam in (0, 0.5) assuming prefix can achieve max_p_pref = lam (WAIT: can prefix achieve max_p_pref < 0.5?!)?
            # Check X = {000, 001, 010, 100} (A0) u {111} (A1): lam = 0.2, p_pref = 0.4!
            # Check optimal lam in [0, 0.5]:
            for lam in [0.2, 0.25, 0.3333, 0.4, 0.45]:
                mp = float(np.max((1-lam)*a0[3] + lam*a1[3]))
                if mp < best_eq3:
                    best_eq3 = mp; best_eq3_cfg = (a0, a1, lam, C01)

print(f"  3-bit equal-size pairs with C(A0,A1) < H(A1): min max_p(suffix) = {best_eq3:.6f}")
if best_eq3_cfg:
    a0, a1, lam, C01 = best_eq3_cfg
    s0 = [bin(u)[2:].zfill(3) for u in range(8) if (a0[0]>>u)&1]
    s1 = [bin(u)[2:].zfill(3) for u in range(8) if (a1[0]>>u)&1]
    print(f"    |A0|=|A1|={a0[1]}, H={a0[4]:.4f}, C(A0,A1)={C01:.4f}, lam={lam}")
    print(f"    p0={np.round(a0[3],4)}, p1={np.round(a1[3],4)}, p_mix={np.round((1-lam)*a0[3]+lam*a1[3],4)}")
    print(f"    A0={s0}\n    A1={s1}")

# Also check if we allow |A0| != |A1| with EQUAL ENTROPY via tensor powers A0^{M0} and A1^{M1} where M0*log|A0| ~ M1*log|A1|?!
# Wait: then A0^{M0} and A1^{M1} have DIFFERENT dimensions unless padded, OR we check ALL pairs of equal-size 4-bit UC families!
print("\nChecking equal-size pairs of 4-bit UC families with C(A0, A1) < H(A1):")
best_eq4 = 1.0; best_eq4_cfg = None
for i in sel:
    for j in sel:
        if szs[i] != szs[j]: continue
        C01 = C_pair_fast(mus[i], mus[j], 4)
        if C01 < Hs[j] - 1e-6:
            # Find best lam in [0.05, 0.49] minimizing max(p_pref_needed, (1-lam)*p0 + lam*p1)
            # First just check min over lam of max((1-lam)*p0 + lam*p1)
            for lam in np.linspace(0.05, 0.49, 45):
                mp = float(np.max((1-lam)*ps[i] + lam*ps[j]))
                if mp < best_eq4:
                    best_eq4 = mp; best_eq4_cfg = (i, j, lam, C01)

print(f"  4-bit equal-size UC pairs with C(A0,A1) < H(A1): min max_p(suffix) = {best_eq4:.6f}")
if best_eq4_cfg:
    i, j, lam, C01 = best_eq4_cfg
    s0 = [bin(u)[2:].zfill(4) for u in range(16) if (uc_list[i]>>u)&1]
    s1 = [bin(u)[2:].zfill(4) for u in range(16) if (uc_list[j]>>u)&1]
    print(f"    |A0|=|A1|={szs[i]}, H={Hs[i]:.4f}, C(A0,A1)={C01:.4f}, lam={lam:.3f}")
    print(f"    p0={np.round(ps[i],4)}, p1={np.round(ps[j],4)}, p_mix={np.round((1-lam)*ps[i]+lam*ps[j],4)}")
    print(f"    A0={s0}\n    A1={s1}")
