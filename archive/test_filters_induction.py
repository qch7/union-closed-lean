import math, random, numpy as np
from test_dl_induction import h_bin, uc_closure, compute_wp_weighted

# Enumerate all filters G of U(P) for small posets P and test:
# 1) Is L(X, Y; pi) >= H(X) for ALL filters G of U(P) and ALL Q-first rle?
# 2) Is the reduced bound after applying induction to Terms 1,2,3:
#    R_bound = p*h(q) + (1-q)*log2(1-p) + p*(1-q)*(L(X1_Q, Y0) - H(X0)) >= 0?
# 3) EVEN BETTER: what about L(X, Y) when Y = Unif(G) for ANY union-closed G subseteq F?

def all_filters(fam):
    # fam is a list of bitmasks (distributive lattice U(P))
    # A filter G is a non-empty subset of fam upward-closed under subset order
    # For small |fam| <= 16, enumerate via antichains of minimal elements!
    m = len(fam)
    # precompute upset[i] = bitmask of indices j with fam[i] subseteq fam[j]
    upset = [0] * m
    for i in range(m):
        u = 0
        for j in range(m):
            if (fam[i] & fam[j]) == fam[i]:
                u |= (1 << j)
        upset[i] = u
    filters = set()
    # BFS over unions of principal upsets
    queue = [upset[i] for i in range(m)]
    for u in queue:
        filters.add(u)
    idx = 0
    flist = list(filters)
    while idx < len(flist):
        cur = flist[idx]
        idx += 1
        for i in range(m):
            nxt = cur | upset[i]
            if nxt not in filters:
                filters.add(nxt)
                flist.append(nxt)
    return flist

print("=== Testing ALL filters G of U(P) on 200 random posets (n=3..6, |U(P)|<=16) ===")
random.seed(42)
min_L_diff = 1e9
min_R_bound = 1e9
worst_L = None
worst_R = None
total_checked = 0

for n in [3, 4, 5, 6]:
    for trial in range(60):
        p_edge = random.choice([0.3, 0.5, 0.7])
        reach = [1 << i for i in range(n)]
        for i in range(n):
            for j in range(i+1, n):
                if random.random() < p_edge:
                    reach[i] |= (1 << j)
        for k in range(n):
            for i in range(n):
                if (reach[i] >> k) & 1:
                    reach[i] |= reach[k]
        fam = uc_closure(reach)
        if len(fam) > 16 or len(fam) <= 2:
            continue
        # pick a maximal element x1
        maximals = [i for i in range(n) if all(not ((reach[i] >> j) & 1) for j in range(n) if j != i)]
        x1 = random.choice(maximals)
        # Q-first rle
        R_set = [i for i in range(n) if i != x1 and ((reach[i] >> x1) & 1)]
        Q_set = [i for i in range(n) if i != x1 and not ((reach[i] >> x1) & 1)]
        def make_rle(subset):
            rem = set(subset)
            res = []
            while rem:
                mx = [i for i in rem if all(not ((reach[i] >> j) & 1) for j in rem if j != i)]
                pick = mx[0]
                res.append(pick)
                rem.remove(pick)
            return res
        order = [x1] + make_rle(Q_set) + make_rle(R_set)
        q_order = make_rle(Q_set)

        # Compute X, X0, X1
        m = len(fam)
        bit1 = 1 << x1
        wX, pX, HX = compute_wp_weighted(fam, [1.0/m]*m, order)
        A = [x for x in fam if not (x & bit1)]
        B = [x ^ bit1 for x in fam if (x & bit1)]
        p = len(B) / m
        wX0, pX0, HX0 = compute_wp_weighted(A, [1.0/len(A)]*len(A), q_order) if len(A) > 0 else ({}, {}, 0.0)
        # Distribution of (X1')_Q on Q_set
        q_mask = sum(1 << i for i in Q_set)
        B_Q_counts = {}
        for x in B:
            y = x & q_mask
            B_Q_counts[y] = B_Q_counts.get(y, 0) + 1
        B_Q_fam = sorted(B_Q_counts.keys())
        B_Q_wt = [B_Q_counts[y] / len(B) for y in B_Q_fam]
        wX1Q, pX1Q, _ = compute_wp_weighted(B_Q_fam, B_Q_wt, q_order)

        filters = all_filters(fam)
        for fmask in filters:
            G = [fam[i] for i in range(m) if (fmask >> i) & 1]
            total_checked += 1
            wY, pY, HY = compute_wp_weighted(G, [1.0/len(G)]*len(G), order)
            L_diff = sum(wX[i]*pY[i] + wY[i]*pX[i] for i in order) - HX
            if L_diff < min_L_diff:
                min_L_diff = L_diff
                worst_L = (n, m, len(G), L_diff)

            # Check R_bound!
            G0 = [x for x in G if not (x & bit1)]
            G1 = [x ^ bit1 for x in G if (x & bit1)]
            q = len(G1) / len(G)
            if len(G0) > 0 and len(G1) > 0:
                wY0, pY0, HY0 = compute_wp_weighted(G0, [1.0/len(G0)]*len(G0), q_order)
                L_X1Q_Y0 = sum(wX1Q.get(i,0)*pY0.get(i,0) + wY0.get(i,0)*pX1Q.get(i,0) for i in q_order)
                R_bound = p * h_bin(q) + (1.0 - q) * math.log2(1.0 - p) + p * (1.0 - q) * (L_X1Q_Y0 - HX0)
                if R_bound < min_R_bound:
                    min_R_bound = R_bound
                    worst_R = (n, m, len(G), p, q, L_X1Q_Y0, HX0, R_bound, L_diff)

print(f"Total (poset, filter) pairs checked: {total_checked}")
print(f"min L_diff  = {min_L_diff:+.10f}  (worst: {worst_L})")
print(f"min R_bound = {min_R_bound:+.10f}  (worst: {worst_R})")
