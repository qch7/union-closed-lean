import math, random, numpy as np

# General exact DP for H(A v b) on ANY bounded-staircase lattice:
#   { (a_1, ..., a_m) : 0 <= a_1 <= ... <= a_m <= U_m, and a_i <= U_i for all i }
# where 0 <= U_1 <= U_2 <= ... <= U_m!
# - For rectangular Grid m x W: U_i = W for all i!
# - For Catalan staircase: U_i = i for i=1..m! (Size = Catalan(m+1)!)
# - For Power-law staircase: U_i = floor(c * i^alpha)!

def exact_H_given_b_general(b, U):
    m = len(b)
    Wmax = U[-1]
    # Precompute C[(l, r, v_lo)] = #{ v_lo <= a_l <= ... <= a_r : a_k <= b[k] }
    C = {}
    for l in range(m):
        for v_lo in range(b[l] + 1):
            dp = [0] * (Wmax + 1)
            for x in range(v_lo, b[l] + 1):
                dp[x] = 1
            C[(l, l, v_lo)] = sum(dp)
            for r in range(l + 1, m):
                ndp = [0] * (Wmax + 1)
                s = 0
                for x in range(v_lo, b[r] + 1):
                    s += dp[x]; ndp[x] = s
                dp = ndp
                C[(l, r, v_lo)] = sum(dp)
    Z = {(0, 0): 1.0}
    E = {(0, 0): 0.0}
    nodes_by_i = [[(0, 0)]] + [[(i, v) for v in range(b[i-1] + 1, U[i-1] + 1)] for i in range(1, m + 1)] + [[(m + 1, Wmax)]]
    for i in range(m + 1):
        for (_, v) in nodes_by_i[i]:
            z_cur = Z.get((i, v), 0.0)
            if z_cur == 0.0: continue
            e_cur = E[(i, v)]
            for j in range(i + 1, m + 2):
                if j == i + 1:
                    W = 1.0; min_w = v
                else:
                    l = i; r = j - 2
                    if b[l] < v: break
                    W = float(C[(l, r, v)])
                    min_w = b[r]
                logW = math.log2(W) if W > 1.0 else 0.0
                for (_, w) in nodes_by_i[j]:
                    if w < min_w: continue
                    Z[(j, w)] = Z.get((j, w), 0.0) + z_cur * W
                    E[(j, w)] = E.get((j, w), 0.0) + e_cur * W + z_cur * W * logW
    Z_tot = Z[(m + 1, Wmax)]
    E_tot = E[(m + 1, Wmax)]
    return math.log2(Z_tot) - E_tot / Z_tot, Z_tot

def sample_uniform_staircase(U, rng):
    # Exact DP counting suffixes to sample uniformly!
    m = len(U); Wmax = U[-1]
    # cnt[i][v] = # of valid (a_i..a_{m-1}) with a_i >= v
    cnt = [[0] * (Wmax + 2) for _ in range(m + 1)]
    for v in range(Wmax + 1): cnt[m][v] = 1
    for i in range(m - 1, -1, -1):
        s = 0
        for v in range(U[i], -1, -1):
            s += cnt[i + 1][v]
            cnt[i][v] = s
    total = cnt[0][0]
    b = []
    v_lo = 0
    for i in range(m):
        r = rng.randrange(cnt[i][v_lo])
        acc = 0
        for v in range(v_lo, U[i] + 1):
            w = cnt[i + 1][v]
            if r < acc + w:
                b.append(v); v_lo = v; break
            acc += w
    return b, total

rng = random.Random(2026)

print("=== 1. HIGH-PRECISION ANTITHETIC MC FOR SQUARE YOUNG LATTICE m x m ===")
for m in [6, 8, 10, 12, 16, 20, 25]:
    U = [m] * m
    N = math.comb(2*m, m)
    H = math.log2(N)
    S = 400 if m <= 12 else (200 if m <= 20 else 100)
    pair_vals = []
    for _ in range(S):
        b, tot = sample_uniform_staircase(U, rng)
        assert tot == N
        # Antithetic dual: reverse and complement b*(i) = m - b[m-1-i]
        b_dual = [m - x for x in reversed(b)]
        h1, z1 = exact_H_given_b_general(b, U)
        h2, z2 = exact_H_given_b_general(b_dual, U)
        pair_vals.append(1.0 - 0.5 * (h1 + h2) / H)
    mean = float(np.mean(pair_vals)); se = float(np.std(pair_vals) / math.sqrt(S))
    print(f"  Grid {m:2d}x{m:2d} (H={H:6.3f}): R_self = {mean:.6f} +/- {se:.5f}")

print("\n=== 2. CATALAN STAIRCASE (U_i = i, SIZE = Catalan(m+1)) ===")
for m in [4, 6, 8, 10, 14, 18]:
    U = list(range(1, m + 1))
    _, N = sample_uniform_staircase(U, rng)
    H = math.log2(N)
    S = 300 if m <= 12 else 150
    vals = []
    for _ in range(S):
        b, _ = sample_uniform_staircase(U, rng)
        hb, z = exact_H_given_b_general(b, U)
        vals.append(1.0 - hb / H)
    mean = float(np.mean(vals)); se = float(np.std(vals) / math.sqrt(S))
    print(f"  Catalan m={m:2d} (N={N:10d}, H={H:6.3f}): R_self = {mean:.6f} +/- {se:.5f}")

print("\n=== 3. INVERTED CATALAN STAIRCASE (L_i <= a_i <= m: wait, dual of Catalan!) ===")
# Dual of Catalan: 0 <= b_1 <= ... <= b_m <= m with b_i >= i - 1!
# Wait: reversing the poset of Catalan flips bottom <-> top!
# In the flipped Catalan, most elements are near the TOP or near the BOTTOM?
# Let's test BOTH by taking U_i = floor(m * (i/m)^p) for p = 0.3, 0.5, 1.0, 2.0, 3.0!
for p_exp in [0.3, 0.5, 1.0, 2.0, 3.0]:
    m = 14
    U = [max(1, int(round(m * ((i + 1) / m) ** p_exp))) for i in range(m)]
    _, N = sample_uniform_staircase(U, rng)
    H = math.log2(N)
    vals = []
    for _ in range(250):
        b, _ = sample_uniform_staircase(U, rng)
        hb, _ = exact_H_given_b_general(b, U)
        vals.append(1.0 - hb / H)
    mean = float(np.mean(vals)); se = float(np.std(vals) / math.sqrt(250))
    print(f"  Power-staircase p={p_exp:3.1f} (m={m}, H={H:6.3f}): R_self = {mean:.6f} +/- {se:.5f}")
