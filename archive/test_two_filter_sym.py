import math, random
from test_R_bound_general import h_bin, uc_closure, compute_wp_weighted, all_filters

print("=== TESTING THE SYMMETRIC TWO-FILTER INEQUALITY ===")
print("L(G1, G2; pi) >= H(G1) + H(G2) - H(G1 cap G2)  for ALL filters G1, G2 of U(P)!")

random.seed(42)
min_diff = 1e9
worst = None
total = 0

for n in [2, 3, 4, 5]:
    for trial in range(40):
        p_edge = random.choice([0.0, 0.25, 0.5, 0.75])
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
        if len(fam) > 16:
            continue
        m = len(fam)
        # rle
        rle = list(range(n-1, -1, -1))
        filters = all_filters(fam)
        if len(filters) > 60:
            filters = random.sample(filters, 60)
        # precompute w, p, H for each filter
        cache = []
        for fmask in filters:
            G = [fam[i] for i in range(m) if (fmask >> i) & 1]
            w, p, H = compute_wp_weighted(G, [1.0/len(G)]*len(G), rle)
            cache.append((fmask, len(G), w, p, H))
        for i in range(len(cache)):
            fm1, sz1, w1, p1, H1 = cache[i]
            for j in range(i, len(cache)):
                fm2, sz2, w2, p2, H2 = cache[j]
                inter = bin(fm1 & fm2).count('1')
                if inter == 0:
                    continue
                total += 1
                L = sum(w1[idx]*p2[idx] + w2[idx]*p1[idx] for idx in rle)
                rhs = H1 + H2 - math.log2(inter)
                diff = L - rhs
                if diff < min_diff:
                    min_diff = diff
                    worst = (n, m, sz1, sz2, inter, L, rhs, diff)

print(f"Total (G1, G2) pairs checked: {total}")
print(f"min [L(G1, G2) - (H(G1) + H(G2) - H(G1 cap G2))] = {min_diff:+.10f}")
print(f"worst: {worst}")
