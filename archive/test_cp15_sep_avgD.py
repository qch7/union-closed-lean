import math, itertools, numpy as np

def D_s(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return x * (1.0 - x) * math.log2((1.0 - x) / x)

def is_uc(F):
    S = set(F)
    for a in F:
        for b in F:
            if (a | b) not in S: return False
    return True

def is_separating(F, n):
    # No duplicate coordinates and no constant (all-0 or all-1) coordinates!
    cols = []
    for b in range(n):
        col = tuple((x >> b) & 1 for x in F)
        if all(v == 0 for v in col) or all(v == 1 for v in col):
            return False
        cols.append(col)
    return len(set(cols)) == n

def closure(gens):
    S = set(gens)
    while True:
        new = set(S)
        lst = list(S)
        for a in lst:
            for b in lst: new.add(a | b)
        if len(new) == len(S): return sorted(S)
        S = new

def D_pi_fast(F, n, perm):
    groups = [F]
    total = 0.0
    invN = 1.0 / len(F)
    for b in perm:
        ng = []
        for g in groups:
            c1 = sum(1 for x in g if (x >> b) & 1)
            if 0 < c1 < len(g):
                total += (len(g) * invN) * D_s(c1 / len(g))
                ng.append([x for x in g if not ((x >> b) & 1)])
                ng.append([x for x in g if ((x >> b) & 1)])
            else:
                ng.append(g)
        groups = ng
    return total

def avg_D_pi_exact(F, n):
    # Exact DP over subsets S <= [n]!! O(n * 2^n * |F|) — exact even for n=8!!
    #Wait: avg_pi D_pi = sum_{S subset [n]} (|S|! (n-1-|S|)! / n!) * sum_{b notin S} E[D(X_b | A_S)]!!
    # OH!! MY!! GOD!! THAT'S EXACT IN O(n 2^n |F|), ZERO SAMPLING NOISE!!
    fact = [math.factorial(k) for k in range(n + 1)]
    inv_nfact = 1.0 / fact[n]
    invN = 1.0 / len(F)
    total = 0.0
    for mask in range(1 << n):
        s = mask.bit_count()
        if s == n: continue
        w_perm = fact[s] * fact[n - 1 - s] * inv_nfact
        # Partition F by mask
        buckets = {}
        for x in F:
            k = x & mask
            if k in buckets: buckets[k].append(x)
            else: buckets[k] = [x]
        for b in range(n):
            if (mask >> b) & 1: continue
            step_val = 0.0
            for g in buckets.values():
                if len(g) <= 1: continue
                c1 = sum(1 for x in g if (x >> b) & 1)
                if 0 < c1 < len(g):
                    step_val += (len(g) * invN) * D_s(c1 / len(g))
            total += w_perm * step_val
    return total

print("=== TEST 1: EXACT avg_pi(D_pi) ON ALL SEPARATING 3-BIT UC FAMILIES ===", flush=True)
sep3 = []
max_avg3 = -99.0; wf3 = None; pos3 = 0
for mask in range(1, 1 << 8):
    F = [x for x in range(8) if (mask >> x) & 1]
    if len(F) < 2 or not is_uc(F) or not is_separating(F, 3): continue
    sep3.append(F)
    av = avg_D_pi_exact(F, 3)
    if av > 1e-10: pos3 += 1
    if av > max_avg3: max_avg3 = av; wf3 = F
print(f"  Separating 3-bit UC families: {len(sep3)} | avg_pi(D_pi) > 0: {pos3}/{len(sep3)} | max = {max_avg3:+.10f} (F={wf3})")

print("\n=== TEST 2: EXACT avg_pi(D_pi) ON SEPARATING 4-BIT, 5-BIT, 6-BIT UC FAMILIES ===", flush=True)
rng = np.random.default_rng(2026)
for n, cnt in [(4, 600), (5, 400), (6, 200)]:
    tested = 0; pos = 0; max_av = -99.0; max_rat = -99.0; wf = None
    for t in range(cnt * 3):
        if tested >= cnt: break
        k_gen = rng.integers(2, n + 4)
        prob = rng.uniform(0.15, 0.55)
        gens = [0] + [sum((1<<b) for b in range(n) if rng.random() < prob) for _ in range(k_gen)]
        F = closure(gens)
        if len(F) < 2 or not is_separating(F, n): continue
        tested += 1
        av = avg_D_pi_exact(F, n)
        H = math.log2(len(F))
        if av > 1e-10: pos += 1
        if av > max_av: max_av = av; wf = (F, av, H)
        if av / H > max_rat: max_rat = av / H
    print(f"  n={n} ({tested} separating UC): avg_pi(D_pi)>0: {pos}/{tested} | max avg = {max_av:+.8f} | max avg/H = {max_rat:+.8f}", flush=True)
    if wf is not None and wf[1] > 1e-10:
        print(f"    worst ex: |F|={len(wf[0])}, avg={wf[1]:+.6f}, H={wf[2]:.4f}, F={wf[0][:12]}", flush=True)

print("\n=== TEST 3: ADVERSARIAL SA TO MAXIMIZE EXACT avg_pi(D_pi) / H OVER SEPARATING 4,5,6-BIT UC ===", flush=True)
for n in [4, 5, 6]:
    best_r = -99.0; best_F = None; best_av = 0.0
    for restart in range(30):
        # Start from random separating UC
        for _ in range(100):
            gens = [0] + [int(rng.integers(1, 1 << n)) for _ in range(rng.integers(3, n + 2))]
            F = closure(gens)
            if len(F) >= 2 and is_separating(F, n): break
        if not is_separating(F, n): continue
        cur_av = avg_D_pi_exact(F, n)
        cur_r = cur_av / math.log2(len(F))
        for it in range(60):
            g2 = list(gens)
            op = rng.integers(0, 3)
            if op == 0 and len(g2) < n + 5: g2.append(int(rng.integers(0, 1 << n)))
            elif op == 1 and len(g2) > 2: g2.pop(int(rng.integers(0, len(g2))))
            else: g2[int(rng.integers(0, len(g2)))] ^= (1 << int(rng.integers(0, n)))
            F2 = closure(g2)
            if len(F2) < 2 or not is_separating(F2, n): continue
            av2 = avg_D_pi_exact(F2, n)
            r2 = av2 / math.log2(len(F2))
            if r2 >= cur_r or rng.random() < 0.08:
                gens = g2; F = F2; cur_av = av2; cur_r = r2
                if cur_r > best_r:
                    best_r = cur_r; best_F = F; best_av = cur_av
    print(f"  n={n} SA (1800 mutations): MAX avg_pi(D_pi)/H = {best_r:+.8f} (avg={best_av:+.6f}, |F|={len(best_F)}, F={best_F[:12]})", flush=True)
