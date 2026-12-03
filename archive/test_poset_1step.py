import math, random
from test_R_bound_general import h_bin, uc_closure, all_filters

print("=== TESTING 1-STEP LEVEL-SET INDUCTION BOUND ON ALL POSETS U(P) ===")
random.seed(42)
min_step = 1e9
worst = None
total = 0

for n in [2, 3, 4, 5, 6]:
    for trial in range(50):
        p_edge = random.choice([0.1, 0.3, 0.5, 0.7, 0.9])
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
        m = len(fam)
        # pick a maximal element x1
        maximals = [i for i in range(n) if all(not ((reach[i] >> j) & 1) for j in range(n) if j != i)]
        x1 = random.choice(maximals)
        bit1 = 1 << x1
        Q_set = [i for i in range(n) if i != x1 and not ((reach[i] >> x1) & 1)]
        q_mask = sum(1 << i for i in Q_set)

        filters = all_filters(fam)
        if len(filters) > 50:
            filters = random.sample(filters, 50)
        # Precompute A_j, B_j for each filter
        parsed = []
        for fmask in filters:
            G = [fam[i] for i in range(m) if (fmask >> i) & 1]
            A = set(x for x in G if not (x & bit1))
            B = set(x ^ bit1 for x in G if (x & bit1))
            parsed.append((A, B))

        for i in range(len(parsed)):
            A1, B1 = parsed[i]
            if len(A1) == 0: continue
            a1, b1 = len(A1), len(B1)
            p = b1 / (a1 + b1)
            for j in range(i, len(parsed)):
                A2, B2 = parsed[j]
                if len(A2) == 0: continue
                a2, b2 = len(A2), len(B2)
                q = b2 / (a2 + b2)
                c00 = len(A1 & A2)
                B12 = B1 & B2
                c11 = len(B12)
                if c00 == 0 or c11 == 0:
                    continue
                N12 = sum(1 for v in B2 if (v & q_mask) in A1)
                N21 = sum(1 for v in B1 if (v & q_mask) in A2)
                x = N12 / c11
                y = N21 / c11
                z = c00 / c11
                step = -(1-q)*h_bin(p) - (1-p)*h_bin(q) + math.log2(1 + z) - (1-p)*(1-q)*math.log2(z) - (1-p)*q*math.log2(x) - p*(1-q)*math.log2(y)
                total += 1
                if step < min_step:
                    min_step = step
                    worst = (n, m, a1, b1, a2, b2, c00, c11, N12, N21, p, q, x, y, z, step)

print(f"Total pairs checked: {total}")
print(f"min 1-step poset bound = {min_step:+.10f}")
print(f"worst: {worst}")
