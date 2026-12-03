import math, random, numpy as np

def sub_H_fast(elems, mask):
    counts = {}
    for e in elems:
        p = e & mask
        counts[p] = counts.get(p, 0) + 1
    N = len(elems)
    return -sum((c / N) * math.log2(c / N) for c in counts.values())

def p_H_in_order(elems, order):
    H_tot = math.log2(len(elems))
    if H_tot < 1e-12: return 1.0
    m = 0; prev_H = 0.0; num = 0.0
    N = len(elems)
    for b in order:
        m |= (1 << b)
        cur_H = sub_H_fast(elems, m)
        dh = cur_H - prev_H
        prev_H = cur_H
        pb = sum(1 for e in elems if (e >> b) & 1) / N
        num += dh * pb
    return num / H_tot

def close_uc(gens):
    s = set(gens)
    changed = True
    while changed:
        changed = False
        lst = list(s)
        for a in lst:
            for b in lst:
                u = a | b
                if u not in s: s.add(u); changed = True
    return tuple(sorted(s))

# Test 1: Random + extremal UC families on n = 6, 7, 8, 9, 10!
rng = random.Random(2026)
for n in [6, 7, 8, 10]:
    min_dec = 2.0; min_inc = 2.0; wit_dec = None; wit_inc = None
    min_maxp = 2.0
    N_sp = 1 << n
    for trial in range(1500):
        # Mix of random generators, sparse low-weight generators, and hypergraph-like generators
        if trial % 3 == 0:
            k = rng.choice([3, 4, 5, 6])
            gens = rng.sample(range(N_sp), k)
            if rng.random() < 0.7: gens[0] = 0
        elif trial % 3 == 1:
            # 1 singleton + sparse pairs/triples (famous low-marginal UC structure!)
            gens = [0]
            for _ in range(rng.choice([3, 4, 5, 6])):
                w = rng.choice([1, 2, 3])
                x = 0
                for b in rng.sample(range(n), w): x |= (1 << b)
                gens.append(x)
        else:
            # Construct UC family with 1 dominant bit + many low-marginal bits
            # e.g. F = {0} x F0 U {1} x F1 where F0 has few bits, F1 has more
            k0 = rng.choice([2, 3, 4])
            gens = [0] + [rng.randrange(1 << (n - 1)) for _ in range(k0)]
            k1 = rng.choice([2, 3, 4])
            gens += [(1 << (n - 1)) | rng.randrange(1 << (n - 1)) for _ in range(k1)]
        f = close_uc(gens)
        if len(f) < 2 or len(f) > 300: continue
        ps = [sum(1 for e in f if (e >> b) & 1) / len(f) for b in range(n)]
        mp = max(ps)
        if mp < min_maxp: min_maxp = mp
        ord_dec = sorted(range(n), key=lambda b: -ps[b])
        ord_inc = sorted(range(n), key=lambda b: ps[b])
        v_dec = p_H_in_order(f, ord_dec)
        v_inc = p_H_in_order(f, ord_inc)
        if v_dec < min_dec: min_dec = v_dec; wit_dec = (len(f), mp, sorted(ps, reverse=True), v_dec, v_inc)
        if v_inc < min_inc: min_inc = v_inc; wit_inc = (len(f), mp, sorted(ps, reverse=True), v_dec, v_inc)
    print(f"[n={n:2d}] min_maxp={min_maxp:.4f} | min p_H(dec)={min_dec:.6f} | min p_H(inc)={min_inc:.6f}")
    print(f"       worst dec: |F|={wit_dec[0]}, maxp={wit_dec[1]:.4f}, ps={np.round(wit_dec[2][:6],3)}, v_dec={wit_dec[3]:.5f}, v_inc={wit_dec[4]:.5f}")

# Test 2: EXPLICIT ADVERSARIAL UC FAMILY!
# Try F = ({0} x F_0) U ({1} x F_1) where bit 1 has p_1 = 0.51, and bits 2..n have p_j < 0.50!
# Example: F_0 = {00..0} U (all sets of size >= k? no, up-set has p > 0.5!)
# Wait: how about F = {empty} U {1} x ({0,1}^m \ {?})?
# Wait: {empty} U ({1} x F_1) where F_1 is {0,1}^m has |F| = 2^m + 1, p_1 = 2^m/(2^m+1), p_j = 2^{m-1}/(2^m+1) = 0.5 - eps!
# What about F = {empty, {2}, {3}, {2,3}} U ({1} x ...) -> still p_2 >= 0.5!
# What about F_1 = {0,1}^m (size 2^m) and F_0 = {empty, {2,3,...,m+1}} (size 2)? Still p_1 ~ 1!
# What about F_0 = all subsets of {2..r+1} (size 2^r, p_2..p_{r+1} = 0.5, p_{r+2}..p_{r+m+1} = 0)
# and F_1 = {1}^r x {0,1}^m (size 2^m) -> Wait, that's our 2-part chain of cubes, which gave EXACTLY 0.500000!
# What about the CLASSIC Frankl-tight family with 1 abundant element:
# F_0 = powerset of {2,3} (4 sets: 00, 01, 10, 11) + wait, F_1 must be closed under union with F_0!
# So F_1 must be an UP-SET relative to F_0!
# Wait: if F_0 = {000, 001, 010, 011} (bits 3,4 free, bit 2 = 0) and F_1 = ...
# Let's search specifically by SA over UC families on n=8 to minimize p_H(dec)!
def sa_min_pH(n=7, steps=2000, seed=7):
    rng = random.Random(seed)
    N_sp = 1 << n
    gens = [0] + rng.sample(range(1, N_sp), 5)
    f = close_uc(gens)
    def score(fam):
        if len(fam) < 2 or len(fam) > 200: return 2.0
        ps = [sum(1 for e in fam if (e >> b) & 1) / len(fam) for b in range(n)]
        ord_dec = sorted(range(n), key=lambda b: -ps[b])
        return p_H_in_order(fam, ord_dec)
    cur = score(f); best = cur; best_f = f
    for step in range(steps):
        ng = list(gens)
        r = rng.random()
        if r < 0.4 and len(ng) < 9:
            ng.append(rng.randrange(1, N_sp))
        elif r < 0.8 and len(ng) > 2:
            ng.pop(rng.randrange(len(ng)))
        else:
            ng[rng.randrange(len(ng))] = rng.randrange(N_sp)
        nf = close_uc(ng)
        ns = score(nf)
        T = 0.02 * (1.0 - step / steps) + 1e-4
        if ns < cur or rng.random() < math.exp((cur - ns) / T):
            gens = ng; f = nf; cur = ns
            if ns < best: best = ns; best_f = nf
    ps = sorted([sum(1 for e in best_f if (e >> b) & 1) / len(best_f) for b in range(n)], reverse=True)
    print(f"[SA n={n}] MIN p_H(dec) = {best:.6f} | |F|={len(best_f)} | ps={np.round(ps, 4)}")

sa_min_pH(n=6, steps=1500, seed=1)
sa_min_pH(n=7, steps=1500, seed=2)
sa_min_pH(n=8, steps=1500, seed=3)
