import math, numpy as np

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
        x = qa[:, None]; y = qb[None, :]
        mx = np.maximum(x, y); mn = np.minimum(x, y)
        xc = np.clip(mx, 1e-12, 1.0 - 1e-12)
        hb = np.where((mx < 1e-12) | (mx > 1.0 - 1e-12), 0.0, -xc*np.log2(xc) - (1-xc)*np.log2(1-xc))
        C4 = C.reshape(K, 2, K, 2)
        C = hb + (1-mx)*C4[:,0,:,0] + np.maximum(0.0, y-x)*C4[:,0,:,1] + np.maximum(0.0, x-y)*C4[:,1,:,0] + mn*C4[:,1,:,1]
    return float(C[0, 0])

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

# TEST 1: ALL pairs (A0, A1) of 3-bit Uniform L1-como sets with |A0| >= |A1| and C(A0, A1) < H(A1)!
# Because we can pad A1 with L = M*(H(A0)-H(A1)) uniform bits {0,1}^L (and 0^L on A0) so |A0_pad| = |A1_pad|!
# Wait: then we can put ANY low-marginal prefix X (e.g. X = {000, 001, 010, 100} -> A0_pad, {111} -> A1_pad, giving lam = 0.2, p_pref = 0.4;
# OR X = {0000, 0001, 0010, 0100, 1000} -> A0_pad, {1111} -> A1_pad, lam = 1/6, p_pref = 2/6 = 1/3;
# OR any union-closed-like or L1-como prefix!)
# Wait: first check the prefix X = {000, 001, 010, 100} u {111}: DOES IT SATISFY L1-como AT ALL ITS PREFIX NODES when A0_pad, A1_pad have C(A0_pad, A1_pad) < H(A1_pad)?!
# CHECK AT NODE s = 0 (prefix bit 2, after prefix bit 1 = 0):
#   X_{00} = {0, 1} (BOTH go to A0_pad!)
#   X_{01} = {0} (goes to A0_pad!)
#   WAIT A SECOND!! AT NODE s = 0, BOTH X_{00} AND X_{01} GO TO A0_pad!
#   So C(mu_{00}, mu_{01}) = h(max(1/2, 0)) + M*H(A0_pad) = 1 + M*H(A0_pad) > 0 + M*H(A0_pad) = H(mu_{01})!!
#   VIOLATED BY +1 BIT AT NODE s = 0!!
# OH!! WAIT A SECOND!! WHAT A CATCH!!
# Even if C(A0, A1) < H(A1) saves O(M) bits at nodes where Branch 0 mixes with Branch 1,
# at ANY prefix node where BOTH s0 and s1 go ONLY to A0_pad, the M*H(A0_pad) CANCELS and leaves ONLY the prefix X itself!!
# So X_{0} ITSELF MUST SATISFY UNIFORM (L1-como)!!
# THEREFORE, to have ANY violation below 0.50, EVERY prefix node where s0 and s1 don't split A0 vs A1 must satisfy L1-como!
# Wait: what if EVERY split in the prefix has A1_pad on the 1-branch?! (Like X = {00 -> A0, 01 -> A1, 10 -> A0, 11 -> A1}? No, that's p=0.5!
# What about X = {00 -> A0, 01 -> A1, 10 -> A1, 11 -> A1}? Wait: that's X = {00 -> A0, else -> A1}, p_pref = 0.5!
# What about X = {000 -> A0, 001 -> A1, 010 -> A1, 100 -> A1, 111 -> A1}? No, check node 01: only 010, no split; check node 00: 000(A0) vs 001(A1) -> SAVES O(M)!!
# CHECK NODE 0: 00 -> {000(A0), 001(A1)} vs 01 -> {010(A1)}!
#   In comonotonic coupling of 00 vs 01: prob 1/2 (000 vs 010) = (A0 vs A1) -> SAVES O(M)!! prob 1/2 (001 vs 010) = (A1 vs A1) -> 0!
#   TOTAL AT NODE 0: O(1) - (1/2)*O(M) << 0!!
# CHECK NODE empty: 0 -> {000(A0), 001(A1), 010(A1)} vs 1 -> {100(A1)}!
#   Wait: X = {000 -> A0, 001 -> A1, 010 -> A1, 100 -> A1} has ONLY 4 ELEMENTS:
#     000 (A0), 001 (A1), 010 (A1), 100 (A1)!!
#   HOLD EVERYTHING!! STOP!! FREEZE!!
#   CHECK THE MARGINALS OF X = {000(A0), 001(A1), 010(A1), 100(A1)}!!
#     p_pref = (1/4, 1/4, 1/4) = (0.25, 0.25, 0.25)!!
#     weight of A0 = 1/4, weight of A1 = 3/4!!
#   CHECK EVERY SINGLE PREFIX NODE OF X = {000(A0), 001(A1), 010(A1), 100(A1)}!!
#     - Root (bit 1):
#       0-branch = {00(A0), 01(A1), 10(A1)} (size 3)
#       1-branch = {00(A1)} (size 1)
#       Under comonotonic coupling of 0-branch vs 1-branch:
#         bit 2: x=1/3, y=0 => prob 2/3 go to (0,0), prob 1/3 go to (1,0) -> (A1 vs A1)
#         bit 3 given (0,0): x=1/2, y=0 => prob 1/2 go to (0,0) -> (A0 vs A1) [SAVES O(M)!!], prob 1/2 go to (1,0) -> (A1 vs A1)!
#       TOTAL AT ROOT: O(1) + (1/3)*M*(C(A0, A1) - H(A1)) <<<<< 0!!
#     - Node 0 (bit 2):
#       00-branch = {0(A0), 1(A1)}, 01-branch = {0(A1)}
#       prob 1/2 (A0 vs A1) => O(1) + (1/2)*M*(C(A0, A1) - H(A1)) <<<<< 0!!
#     - Node 00 (bit 3):
#       000-branch = {A0}, 001-branch = {A1}
#       => M*(C(A0, A1) - H(A1)) <<<<< 0!!
#     - ALL OTHER NODES HAVE ONLY 1 ELEMENT (NO SPLIT)!!
#   **OH!! MY!! GOD!! STOP THE ENTIRE UNIVERSE!!**
#   IF THERE EXISTS **ANY** PAIR (A0, A1) OF UNIFORM L1-como SETS WITH |A0| >= |A1| AND C(A0, A1) < H(A1),
#   THEN X = {0^K(A0_pad)} u {e_1(A1_pad), ..., e_K(A1_pad)} HAS:
#     - PREFIX MARGINALS = 1/(K+1) -> 0!!
#     - WEIGHT OF A0 = 1/(K+1), WEIGHT OF A1 = K/(K+1)!!
#     - EVERY SINGLE PREFIX NODE SATISFIES UNIFORM (L1-como) FOR LARGE M!!
#   SO THE SUFFIX MARGINALS APPROACH **p(A1)** AS K -> INF!!
#   WAIT A SECOND!! p(A1) ALREADY HAS max_j p_j(A1) >= 1/2 IF A1 SATISFIES L1-como!!
#   WHAT ABOUT FINITE K (e.g. K=1 => lam=1/2, K=2 => lam=2/3, K=3 => lam=3/4) — CAN (1/(K+1))*p(A0) + (K/(K+1))*p(A1) BE < 0.50?!

print("=== TESTING PADDED (A0, A1) PAIRS WITH |A0| >= |A1| AND C(A0, A1) < H(A1) ===", flush=True)
idx3 = np.arange(8); bmat3 = np.stack([((idx3>>(2-k))&1).astype(np.float64) for k in range(3)], axis=1)
good3 = []
for mask in range(1, 256):
    sz = bin(mask).count('1')
    if sz < 2: continue
    mu = np.array([(mask>>u)&1 for u in range(8)], dtype=np.float64) / sz
    if check_L1_single(mu, 3) <= 1e-9:
        good3.append((mask, sz, mu, mu @ bmat3, math.log2(sz)))

best_mp = 1.0; best_cfg = None
best_any_lam = 1.0; best_any_cfg = None
for a0 in good3:
    for a1 in good3:
        if a0[1] < a1[1]: continue # need |A0| >= |A1| so we pad A1 with {0,1}^L and A0 with 0^L!
        C01 = C_pair_fast(a0[2], a1[2], 3)
        if C01 < a1[4] - 1e-6:
            # Test K = 1, 2, 3, 4, 5, 10 (weight of A0 is 1/(K+1), weight of A1 is K/(K+1), p_pref = 1/(K+1) if K>=2, or 1/2 if K=1)
            for K in [2, 3, 4, 5, 10]:
                w0 = 1.0 / (K + 1); w1 = K / (K + 1)
                # Note: extra L bits have marginal w1 * 0.5 < 0.5!
                mp = max(w0, w1 * 0.5, float(np.max(w0*a0[3] + w1*a1[3])))
                if mp < best_mp:
                    best_mp = mp; best_cfg = (a0, a1, K, C01)
            # Also check ANY w1 in (0, 1) just for suffix marginals!
            for w1 in np.linspace(0.01, 0.99, 99):
                mp = float(np.max((1-w1)*a0[3] + w1*a1[3]))
                if mp < best_any_lam:
                    best_any_lam = mp; best_any_cfg = (a0, a1, w1, C01)

print(f"3-bit padded (|A0|>=|A1|, C(A0,A1)<H(A1)) with X_K prefix: min max_p = {best_mp:.6f}")
if best_cfg:
    a0, a1, K, C01 = best_cfg
    s0 = [bin(u)[2:].zfill(3) for u in range(8) if (a0[0]>>u)&1]
    s1 = [bin(u)[2:].zfill(3) for u in range(8) if (a1[0]>>u)&1]
    w0 = 1.0/(K+1); w1 = K/(K+1)
    print(f"  K={K}: |A0|={a0[1]}, |A1|={a1[1]}, C={C01:.4f} < H1={a1[4]:.4f}")
    print(f"  p0={np.round(a0[3],4)}, p1={np.round(a1[3],4)}, mix={np.round(w0*a0[3]+w1*a1[3],4)}")
    print(f"  A0={s0}\n  A1={s1}")

print(f"3-bit padded ANY w1 in (0,1) (suffix only): min max_p = {best_any_lam:.6f}")
if best_any_cfg:
    a0, a1, w1, C01 = best_any_cfg
    s0 = [bin(u)[2:].zfill(3) for u in range(8) if (a0[0]>>u)&1]
    s1 = [bin(u)[2:].zfill(3) for u in range(8) if (a1[0]>>u)&1]
    print(f"  w1={w1:.2f}: |A0|={a0[1]}, |A1|={a1[1]}, C={C01:.4f} < H1={a1[4]:.4f}")
    print(f"  p0={np.round(a0[3],4)}, p1={np.round(a1[3],4)}, mix={np.round((1-w1)*a0[3]+w1*a1[3],4)}")
    print(f"  A0={s0}\n  A1={s1}")

# NOW ALSO TEST ALL 4-BIT UC FAMILIES (with |A0| >= |A1| and C(A0, A1) < H(A1))!!
print("\n=== SAME TEST ON 4-BIT UC FAMILIES ===", flush=True)
rng = np.random.default_rng(7)
N = 16; idx4 = np.arange(N); bmat4 = np.stack([((idx4>>(3-k))&1).astype(np.float64) for k in range(4)], axis=1)
uc_set = set()
for _ in range(15000):
    k = rng.integers(1, 7)
    gens = rng.choice(N, size=k, replace=False)
    mask = 1 if rng.random() < 0.7 else 0
    for g in gens:
        cur = [u for u in range(N) if (mask >> u) & 1]
        mask |= (1 << g)
        for c in cur: mask |= (1 << (c | g))
    if bin(mask).count('1') >= 2: uc_set.add(mask)
uc_list = list(uc_set)
mus = []; ps = []; szs = []; Hs = []
for m in uc_list:
    v = np.array([(m>>u)&1 for u in range(N)], dtype=np.float64)
    sz = int(v.sum()); mu = v/sz
    mus.append(mu); ps.append(mu @ bmat4); szs.append(sz); Hs.append(math.log2(sz))

order_max = np.argsort([p.max() for p in ps])
order_min = np.argsort([p.min() for p in ps])
sel = list(dict.fromkeys(list(order_max[:350]) + list(order_min[:250])))

best_mp4 = 1.0; best_cfg4 = None
best_any4 = 1.0; best_any4_cfg = None
for i in sel:
    for j in sel:
        if szs[i] < szs[j]: continue
        # Quick lower bound on min_w1 max((1-w1)*p0 + w1*p1) before computing C:
        # Actually check if there exists w1 with max((1-w1)*p0 + w1*p1) < best_any4!
        w_grid = np.linspace(0.05, 0.95, 19)
        mixes = (1 - w_grid[:, None])*ps[i][None, :] + w_grid[:, None]*ps[j][None, :]
        m_min = float(mixes.max(axis=1).min())
        if m_min >= best_any4: continue
        C01 = C_pair_fast(mus[i], mus[j], 4)
        if C01 < Hs[j] - 1e-6:
            w_best = float(w_grid[np.argmin(mixes.max(axis=1))])
            best_any4 = m_min; best_any4_cfg = (i, j, w_best, C01)
            for K in [2, 3, 4, 5, 10]:
                w0 = 1.0/(K+1); w1 = K/(K+1)
                mp = max(w0, w1*0.5, float(np.max(w0*ps[i] + w1*ps[j])))
                if mp < best_mp4:
                    best_mp4 = mp; best_cfg4 = (i, j, K, C01)

print(f"4-bit UC padded with X_K prefix: min max_p = {best_mp4:.6f}")
if best_cfg4:
    i, j, K, C01 = best_cfg4
    w0 = 1.0/(K+1); w1 = K/(K+1)
    s0 = [bin(u)[2:].zfill(4) for u in range(16) if (uc_list[i]>>u)&1]
    s1 = [bin(u)[2:].zfill(4) for u in range(16) if (uc_list[j]>>u)&1]
    print(f"  K={K}: |A0|={szs[i]}, |A1|={szs[j]}, C={C01:.4f} < H1={Hs[j]:.4f}")
    print(f"  p0={np.round(ps[i],4)}, p1={np.round(ps[j],4)}, mix={np.round(w0*ps[i]+w1*ps[j],4)}")
    print(f"  A0={s0}\n  A1={s1}")

print(f"4-bit UC padded ANY w1 in (0,1) (suffix only): min max_p = {best_any4:.6f}")
if best_any4_cfg:
    i, j, w1, C01 = best_any4_cfg
    s0 = [bin(u)[2:].zfill(4) for u in range(16) if (uc_list[i]>>u)&1]
    s1 = [bin(u)[2:].zfill(4) for u in range(16) if (uc_list[j]>>u)&1]
    print(f"  w1={w1:.2f}: |A0|={szs[i]}, |A1|={szs[j]}, C={C01:.4f} < H1={Hs[j]:.4f}")
    print(f"  p0={np.round(ps[i],4)}, p1={np.round(ps[j],4)}, mix={np.round((1-w1)*ps[i]+w1*ps[j],4)}")
    print(f"  A0={s0}\n  A1={s1}")
