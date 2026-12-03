import math
from test_R_bound_general import h_bin, compute_wp_weighted

# Adversarial construction on 2^{[2d + 1]}!
# Ground set: {0} (the switch x1), X = {1..d}, Y = {d+1..2d}.
# Let A1 = {S : X subseteq S} (size 2^d), A2 = {S : Y subseteq S} (size 2^d).
# Wait: we need E to be a filter containing A1? No, B1 = A1 U E, B2 = A2 U E, where E is ANY filter!
# For example, let E = {S : |S| >= 2d - k} (all sets missing at most k elements), or E = {S : T subseteq S}
# where T has half of X and half of Y!
# Let's test T = first d/2 of X and first d/2 of Y! Then |E| = 2^d, wait we want |E| << 2^d,
# so let T have (d - s) elements of X and (d - s) elements of Y! Then |E| = 2^{2s}!
# Wait: |A1 cap E| = 2^s, |A2 cap E| = 2^s, |E| = 2^{2s}, |A1 cap A2| = 1!
# So c00 = 1, c01 = 2^s, c10 = 2^s, c11 = 2^{2s}!!

for d in [3, 4, 5, 6]:
    n = 2*d + 1
    X_mask = ((1 << d) - 1) << 1
    Y_mask = ((1 << d) - 1) << (1 + d)
    all_XY = X_mask | Y_mask
    for s in range(1, d):
        # T misses last s bits of X and last s bits of Y
        T_X = ((1 << (d - s)) - 1) << 1
        T_Y = ((1 << (d - s)) - 1) << (1 + d)
        T_mask = T_X | T_Y

        A1 = [m for m in range(0, 1 << n, 2) if (m & X_mask) == X_mask]
        A2 = [m for m in range(0, 1 << n, 2) if (m & Y_mask) == Y_mask]
        E  = [m for m in range(0, 1 << n, 2) if (m & T_mask) == T_mask]

        B1 = sorted(set(A1) | set(E))
        B2 = sorted(set(A2) | set(E))
        G1 = A1 + [m | 1 for m in B1]
        G2 = A2 + [m | 1 for m in B2]
        inter = len(set(G1) & set(G2))

        order = list(range(n)) # 0 first, then X, then Y
        w1, p1, H1 = compute_wp_weighted(G1, [1.0/len(G1)]*len(G1), order)
        w2, p2, H2 = compute_wp_weighted(G2, [1.0/len(G2)]*len(G2), order)
        L = sum(w1[i]*p2[i] + w2[i]*p1[i] for i in order)
        rhs = H1 + H2 - math.log2(inter)
        print(f"d={d}, s={s}: |G1|={len(G1)}, |G2|={len(G2)}, |cap|={inter}, p={len(B1)/len(G1):.4f}, L={L:.6f}, rhs={rhs:.6f}, L-rhs={L-rhs:+.6f}")
