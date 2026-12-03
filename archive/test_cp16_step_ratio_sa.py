import math, numpy as np

def D_s(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return x * (1.0 - x) * math.log2((1.0 - x) / x)

def h_s(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

def closure(gens):
    S = set(gens)
    while True:
        lst = list(S)
        new = set(S)
        for a in lst:
            for b in lst: new.add(a | b)
        if len(new) == len(S): return sorted(S)
        S = new

def check_step_ratio(F, prefix_mask, rem_bits):
    N = len(F)
    buckets = {}
    for x in F:
        k = x & prefix_mask
        buckets.setdefault(k, []).append(x)
    best_rat = 999.0; best_j = -1
    for j in rem_bits:
        ED = 0.0; EH = 0.0
        for g in buckets.values():
            m = len(g)
            if m <= 1: continue
            c1 = sum(1 for x in g if (x >> j) & 1)
            if 0 < c1 < m:
                p = c1 / m
                ED += (m / N) * D_s(p)
                EH += (m / N) * h_s(p)
        if EH > 1e-12:
            rat = ED / EH
            if rat < best_rat:
                best_rat = rat; best_j = j
    return best_rat

# Test 1: Generalized F_{M, q}:
# What if in fiber e_a, we put (e_a, empty), (e_a, {a}), AND K different "almost-all-1" sets? No, all-1 is just 1 set.
# What if we put (e_a, empty) PLUS k copies of a SINGLETON? No, distinct sets!
# Wait: what if we put (e_a, {a}) ONLY (no empty!), plus (e_a, [M])? That's only 2 sets (p=0.5)!
# What if we put (e_a, empty), (e_a, S_1), (e_a, S_2), ..., where S_i are subsets containing a?
# Let's run targeted SA on (gens, S) to MAXIMIZE rho(F, S) = min_{j not in S} E[D(X_j|U_S)] / E[h(X_j|U_S)]!
print("=== TEST 1: TARGETED SA MAXIMIZING rho(F, S) OVER GENERAL UC FAMILIES ===", flush=True)
rng = np.random.default_rng(777)
for n, s_sz in [(6, 3), (8, 4), (10, 5)]:
    pmask = (1 << s_sz) - 1
    rem = list(range(s_sz, n))
    best_r = -99.0; best_F = None
    for restart in range(15):
        # Start from F_{s_sz} if s_sz == n - s_sz else random
        if restart == 0 and n == 2 * s_sz:
            all_t = ((1 << s_sz) - 1) << s_sz
            gens = []
            for a in range(s_sz):
                ea = 1 << a
                gens.extend([ea, ea | (1 << (s_sz + a)), ea | all_t])
        else:
            k = int(rng.integers(3, n + 4))
            gens = [int(rng.integers(0, 1 << n)) for _ in range(k)]
        F = closure(gens)
        if len(F) < 3 or len(F) > 400: continue
        cur_r = check_step_ratio(F, pmask, rem)
        if cur_r > 900: cur_r = -99.0
        cur_gens = list(set(gens))
        for step in range(150):
            T = 0.03 * (0.98 ** step)
            cand = list(cur_gens)
            act = rng.random()
            if act < 0.35 and len(cand) > 3:
                cand.pop(int(rng.integers(0, len(cand))))
            elif act < 0.70:
                cand.append(int(rng.integers(0, 1 << n)))
            else:
                idx = int(rng.integers(0, len(cand)))
                cand[idx] ^= (1 << int(rng.integers(0, n)))
            F2 = closure(cand)
            if len(F2) < 3 or len(F2) > 400: continue
            r2 = check_step_ratio(F2, pmask, rem)
            if r2 > 900: continue
            if r2 > cur_r or rng.random() < math.exp((r2 - cur_r) / max(T, 1e-4)):
                cur_r = r2; cur_gens = cand; F = F2
                if r2 > best_r:
                    best_r = r2; best_F = F2
    print(f"  n={n:2d} |S|={s_sz} | BEST rho(F, S) = {best_r:+.6f} | |F|={len(best_F) if best_F else 0}", flush=True)

# Test 2: What if |S| is SMALL (e.g. |S| = 1 or 2) or LARGE (|S| = n - 2 or n - 3)?
print("\n=== TEST 2: SA OVER VARIOUS |S| AT n=8 ===", flush=True)
n = 8
for s_sz in [1, 2, 3, 4, 5, 6]:
    pmask = (1 << s_sz) - 1
    rem = list(range(s_sz, n))
    best_r = -99.0; best_N = 0
    for restart in range(12):
        k = int(rng.integers(3, 10))
        gens = [int(rng.integers(0, 1 << n)) for _ in range(k)]
        F = closure(gens)
        if len(F) < 3 or len(F) > 256: continue
        cur_r = check_step_ratio(F, pmask, rem)
        if cur_r > 900: cur_r = -99.0
        cur_gens = list(set(gens))
        for step in range(120):
            T = 0.03 * (0.98 ** step)
            cand = list(cur_gens)
            act = rng.random()
            if act < 0.35 and len(cand) > 3:
                cand.pop(int(rng.integers(0, len(cand))))
            elif act < 0.70:
                cand.append(int(rng.integers(0, 1 << n)))
            else:
                idx = int(rng.integers(0, len(cand)))
                cand[idx] ^= (1 << int(rng.integers(0, n)))
            F2 = closure(cand)
            if len(F2) < 3 or len(F2) > 256: continue
            r2 = check_step_ratio(F2, pmask, rem)
            if r2 > 900: continue
            if r2 > cur_r or rng.random() < math.exp((r2 - cur_r) / max(T, 1e-4)):
                cur_r = r2; cur_gens = cand
                if r2 > best_r:
                    best_r = r2; best_N = len(F2)
    print(f"  n=8 |S|={s_sz} | BEST rho(F, S) = {best_r:+.6f} | |F|={best_N}", flush=True)

# Test 3: Check Greedy-D on F_3, F_4, F_5!
print("\n=== TEST 3: GREEDY-D ON F_3, F_4, F_5 ===", flush=True)
for M in [3, 4, 5]:
    n = 2 * M
    all_t = ((1 << M) - 1) << M
    gens = []
    for a in range(M):
        ea = 1 << a
        gens.extend([ea, ea | (1 << (M + a)), ea | all_t])
    F = closure(gens)
    N = len(F); H = math.log2(N)
    # Run Greedy-D
    rem = list(range(n))
    groups = [F]
    tot_D = 0.0; max_step_D = -99.0
    perm = []
    while rem:
        best_j = -1; best_d = 999.0
        for j in rem:
            d = 0.0
            for g in groups:
                m = len(g)
                if m <= 1: continue
                c1 = sum(1 for x in g if (x >> j) & 1)
                if 0 < c1 < m:
                    d += (m / N) * D_s(c1 / m)
            if d < best_d:
                best_d = d; best_j = j
        perm.append(best_j); rem.remove(best_j)
        tot_D += best_d
        if best_d > max_step_D: max_step_D = best_d
        ng = []
        for g in groups:
            g0 = [x for x in g if not ((x >> best_j) & 1)]
            g1 = [x for x in g if ((x >> best_j) & 1)]
            if g0: ng.append(g0)
            if g1: ng.append(g1)
        groups = ng
    print(f"  F_{M}: |F|={N:3d} H={H:.3f} | Greedy-D total = {tot_D:+.6f} (ratio={tot_D/H:+.6f}) | max_step_D = {max_step_D:+.6f} | perm={perm}", flush=True)
