import math, random, numpy as np

# Exact O(m^4) DP for H(A v b) on m x m Young lattice for ANY fixed path b = (b_1, ..., b_m)!
# A path a = (a_1, ..., a_m) has 0 <= a_1 <= ... <= a_m <= m.
# Given fixed b: u = max(a, b) satisfies b_i <= u_i <= m and u_1 <= ... <= u_m.
# Notice: u is determined by the set of indices where u_i > b_i, plus the values u_i there!
# Even simpler: track the state at step i = 1..m!
#Wait: for a fixed u >= b, the number of a's with max(a, b) = u is:
#   count(u) = # { 0 <= a_1 <= ... <= a_m <= m : for each i, a_i = u_i if u_i > b_i, else a_i <= b_i }.
# Look! If we process i = 1..m, whenever u_i > b_i, a_i is PINNED to u_i (resetting the coupling between left and right!).
# Between two pinned indices l-1 (with value v_prev = u_{l-1}, or 0 if l=1) and r+1 (with value v_next = u_{r+1}, or m if r=m),
# ALL indices i in [l..r] have u_i = b_i, so a_l..a_r just satisfy:
#   v_prev <= a_l <= a_{l+1} <= ... <= a_r <= min(b_r, v_next)  AND  a_i <= b_i for all i in [l..r]!
# Let C(l, r, v_lo, v_hi) = #{ v_lo <= a_l <= ... <= a_r <= v_hi : a_i <= b_i for all i in [l..r] }!
# Then count(u) is EXACTLY the PRODUCT of C(l, r, u_{l-1}, u_{r+1}) over all maximal touching blocks [l..r]!!
# Therefore, in the DAG whose vertices are (i, v) with i in {0..m+1} (0=start with v=0, m+1=end with v=m;
# for 1<=i<=m, v in {b_i+1 .. m} represents a PINNED point u_i = v > b_i!),
# an edge from (i, v) to (j, w) (with i < j and v <= w) means indices i+1 .. j-1 ALL touch b (u_k = b_k)
# AND requires b_k >= v for all k in [i+1..j-1] AND w >= b_{j-1} (if j > i+1)!
# Its multiplicative weight is W((i,v) -> (j,w)) = C(i+1, j-1, v, w) (or 1 if j == i+1)!
# Since N = total sum of products over all paths from (0,0) to (m+1,m),
#   sum_u count(u) log2(count(u))  is computed in ONE forward pass over the DAG!
#   Let Z[node] = sum of weights of paths from start to node,
#   and E[node] = sum of (weight * log2(weight)) of paths from start to node!
#   When extending by edge weight W:
#     Z_new += Z_old * W
#     E_new += E_old * W + Z_old * W * log2(W)!!
#   At end node (m+1, m): Z[end] MUST equal C(2m, m) (exact self-check!!),
#   and H(A v b) = log2(Z[end]) - E[end] / Z[end]!!

def exact_H_given_b(b, m):
    # b is list of length m, 0 <= b[0] <= ... <= b[m-1] <= m
    # Precompute C(l, r, v_lo, v_hi) for 0 <= l <= r < m!
    # Actually we only need C(l, r, v_lo, v_hi) when b[l] >= v_lo and v_hi >= b[r] (Wait: for edge (i,v)->(j,w),
    # u_{l..r} = b_{l..r} requires v <= b[l] and b[r] <= w! Wait: a_r <= b[r] <= w is automatic if w >= b[r]!).
    # Wait: DOES a_r <= w hold automatically if u_{r} = b[r] <= u_{r+1} = w? YES, because a_r <= b[r] <= w!
    # SO C(l, r, v_lo, v_hi) DOES NOT EVEN DEPEND ON v_hi (as long as v_hi >= b[r])!!
    # Check: a_l >= v_lo, a_l <= a_{l+1} <= ... <= a_r, and a_k <= b[k] for k=l..r.
    # Since b[r] <= v_hi, a_r <= b[r] <= v_hi is AUTOMATIC!!
    # THAT MAKES IT O(m^3)!! SUPER FAST!!

    # Compute C[l][r][v_lo] for 0 <= l <= r < m and 0 <= v_lo <= b[l]:
    # DP: for fixed l and v_lo, let dp[k][x] = # ways for a_l..a_k with a_k = x (v_lo <= x <= b[k]).
    C = {}
    for l in range(m):
        for v_lo in range(b[l] + 1):
            # k = l: a_l in [v_lo .. b[l]]
            dp = [0] * (m + 1)
            for x in range(v_lo, b[l] + 1):
                dp[x] = 1
            C[(l, l, v_lo)] = sum(dp)
            for r in range(l + 1, m):
                ndp = [0] * (m + 1)
                s = 0
                for x in range(v_lo, b[r] + 1):
                    s += dp[x]
                    ndp[x] = s
                dp = ndp
                C[(l, r, v_lo)] = sum(dp)

    # Nodes: (i, v) where i=0 has v=0; i=1..m has v in b[i-1]+1 .. m; i=m+1 has v=m.
    # Use float64 (or log-space? For m<=20, C(40,20) ~ 1.37e11, exact in float64? Wait: 2^53 ~ 9e15, so exact up to m=26!)
    Z = {(0, 0): 1.0}
    E = {(0, 0): 0.0}
    # Process i = 0..m
    nodes_by_i = [[(0, 0)]] + [[(i, v) for v in range(b[i-1] + 1, m + 1)] for i in range(1, m + 1)] + [[(m + 1, m)]]
    for i in range(m + 1):
        for (_, v) in nodes_by_i[i]:
            z_cur = Z.get((i, v), 0.0)
            if z_cur == 0.0: continue
            e_cur = E[(i, v)]
            for j in range(i + 1, m + 2):
                # Touching block is 0-indexed [l..r] = [i .. j-2] (length j - i - 1)
                if j == i + 1:
                    W = 1.0
                    min_w = v
                else:
                    l = i; r = j - 2
                    if b[l] < v:
                        break # cannot touch b[l] if v > b[l]!
                    W = float(C[(l, r, v)])
                    min_w = b[r]
                logW = math.log2(W) if W > 1.0 else 0.0
                for (_, w) in nodes_by_i[j]:
                    if w < min_w: continue
                    Z[(j, w)] = Z.get((j, w), 0.0) + z_cur * W
                    E[(j, w)] = E.get((j, w), 0.0) + e_cur * W + z_cur * W * logW
    Z_tot = Z[(m + 1, m)]
    E_tot = E[(m + 1, m)]
    return math.log2(Z_tot) - E_tot / Z_tot, Z_tot

# Self-check on m=2, 3, 4, 5, 6 (exact over ALL b for m<=6!)
for m in [2, 3, 4, 5, 6]:
    paths = []
    def gen(idx, prev, cur):
        if idx == m: paths.append(tuple(cur)); return
        for v in range(prev, m + 1):
            cur.append(v); gen(idx + 1, v, cur); cur.pop()
    gen(0, 0, [])
    N = math.comb(2*m, m)
    H = math.log2(N)
    tot = 0.0
    for b in paths:
        hb, z = exact_H_given_b(b, m)
        assert abs(z - N) < 1e-6, f"mismatch {z} vs {N}"
        tot += hb
    print(f"  EXACT Grid {m:2d}x{m:2d} (N={N:6d}, H={H:6.3f}): R_self = {1.0 - (tot/len(paths))/H:.6f}")

# Now sample UNIFORM random lattice paths for m = 8, 10, 12, 16, 20, 24!
# Uniform lattice path = random subset of m steps "Right" out of 2m steps!
rng = random.Random(2026)
for m in [8, 10, 12, 16, 20, 24]:
    N = math.comb(2*m, m)
    H = math.log2(N)
    S = 300 if m <= 16 else 120
    vals = []
    for _ in range(S):
        # Generate uniform path: choose m positions in 0..2m-1 to be UP, rest RIGHT
        ups = set(rng.sample(range(2*m), m))
        y = 0; b = []
        for step in range(2*m):
            if step in ups: y += 1
            else: b.append(y)
        hb, z = exact_H_given_b(b, m)
        vals.append(1.0 - hb / H)
    mean = float(np.mean(vals)); se = float(np.std(vals) / math.sqrt(S))
    print(f"  MC-{S:3d} Grid {m:2d}x{m:2d} (H={H:6.3f}): R_self = {mean:.6f} +/- {se:.5f}")
