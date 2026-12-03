import math, random, numpy as np

def sub_H_fast(elems, mask):
    counts = {}
    for e in elems:
        p = e & mask
        counts[p] = counts.get(p, 0) + 1
    N = len(elems)
    return -sum((c / N) * math.log2(c / N) for c in counts.values())

def eval_pH_dec(elems, n):
    N = len(elems)
    H_tot = math.log2(N)
    if H_tot < 1e-12: return 1.0, []
    ps = [sum(1 for e in elems if (e >> b) & 1) / N for b in range(n)]
    order = sorted(range(n), key=lambda b: -ps[b])
    m = 0; prev_H = 0.0; num = 0.0
    for b in order:
        m |= (1 << b)
        cur_H = sub_H_fast(elems, m)
        dh = cur_H - prev_H
        prev_H = cur_H
        num += dh * ps[b]
    return num / H_tot, sorted(ps, reverse=True)

def close_uc(gens, cap=4000):
    s = set(gens)
    lst = list(s)
    idx = 0
    while idx < len(lst):
        a = lst[idx]
        for j in range(idx + 1):
            u = a | lst[j]
            if u not in s:
                s.add(u); lst.append(u)
                if len(lst) > cap: return None
        idx += 1
    return tuple(lst)

# 1. Explicit adversarial families!
# (a) {empty} U ({1} x {0,1}^K) for K = 1..10
for K in [1, 2, 3, 5, 8]:
    fam = [0] + [(1 << K) | x for x in range(1 << K)]
    v, ps = eval_pH_dec(fam, K + 1)
    print(f"[empty U 1 x cube K={K:2d}] |F|={len(fam):4d}, pH_dec = {v:.8f}, ps[:3]={np.round(ps[:3],5)}")

# (b) Famous "barely 1/2" UC families:
#     F = {0} U {sets in {0,1}^K containing a fixed element? no}
#     Try: F = (down-set? no) Try: F0 = {empty, {2,3}, {2,4}, {3,4}, {2,3,4}} U {1} x {0,1}^3 (on 4 bits!)
#     WAIT: Try F0 = a small UC family of size M0 on K bits, F1 = {0,1}^K (size 2^K)!
#     Here p_1 = 2^K / (2^K + M0) > 1/2, and for j>=2, p_j = (2^{K-1} + M0*p_j(F0)) / (2^K + M0)!
#     If p_j(F0) < 1/2 for MANY j (say F0 = {00..0, 10..0, 10..0? no, F0 = {0}^K U {2} x {0,1}^{r}}):
for K in [5, 6, 7, 8]:
    for r in range(1, K):
        # F0 = {0^K} U ({1} on bit 0, {0,1}^r on bits 1..r, 0 on bits r+1..K-1) -> size 1 + 2^r
        # Wait: even better, F0 = {0,1}^r x 0^{K-r} (size 2^r)!
        # F = ({0} x F0) U ({1} x {0,1}^K) -> UC! Because F0 subset {0,1}^K!
        # Wait: bits 0..r-1 have p = 1/2, bit K has p = 2^K/(2^K+2^r) > 1/2, bits r..K-1 have p = 2^{K-1}/(2^K+2^r) < 1/2!
        fam = [x for x in range(1 << r)] + [(1 << K) | x for x in range(1 << K)]
        v, ps = eval_pH_dec(fam, K + 1)
        if v < 0.5005:
            print(f"[cube-jump K={K}, r={r}] |F|={len(fam)}, pH_dec = {v:.8f}, ps={np.round(ps,4)}")

# (c) WAIT A SECOND!! WHAT ABOUT F0 = {0,1}^r x 0^{K-r} AND F1 = {0,1}^K \ {0^K}?! NO, 0^K is in F0 so F0 U F1 = {0,1}^K if 0^K in F1.
#     Wait: if 0^K NOT in F1, F0 U F1 still needs F0_i U F1_j in F1, which holds for ANY up-set F1!
#     TEST F0 = {0,1}^r x 0^{K-r} and F1 = {x in {0,1}^K : x != 0^K} (NO, up-set of weight >= 1)!
for K in [5, 6, 7, 8]:
    for r in range(1, K):
        # F0 = {0,1}^r x 0^{K-r}, F1 = {0,1}^K \ {0^K}: check UC! If a in F0 and b in F1, b != 0 => a|b != 0 => in F1! YES!
        fam = [x for x in range(1 << r)] + [(1 << K) | x for x in range(1, 1 << K)]
        v, ps = eval_pH_dec(fam, K + 1)
        if v < 0.502:
            print(f"[cube-no0 K={K}, r={r}] |F|={len(fam)}, pH_dec = {v:.8f}, ps={np.round(ps[:4],4)}")

# (d) TEST F0 = union-closed family of size ~ 2^K (e.g. up-set of {0..r-1} OR chain of cubes) + F1 = cube!
#     WAIT: What about F = ALL sets of size >= 2 in {0,1}^n PLUS empty set?!
for n in [4, 5, 6, 7, 8]:
    for thr in [1, 2, 3]:
        fam = [0] + [x for x in range(1, 1 << n) if bin(x).count("1") >= thr]
        v, ps = eval_pH_dec(fam, n)
        if v < 0.52:
            print(f"[empty + weight>={thr}, n={n}] |F|={len(fam)}, pH_dec = {v:.8f}, ps[0]={ps[0]:.4f}")

# (e) TEST HYPERGRAPH / FRANKL-EXTREMAL: F = UC closure of (singletons/pairs) where ONE bit is 0.500 and others < 0.500!
#     Specifically: F0 = powerset of {1..a} (size 2^a) + F1 = powerset of {1..a} x {b bits, not all 0}? No, try SA on n=7,8,9,10 with larger cap=600!
def heavy_sa(n, restarts=8, steps=2000, seed=100):
    rng = random.Random(seed)
    N_sp = 1 << n
    global_best = 2.0; global_wit = None
    for rs in range(restarts):
        # Initialize with diverse structured UC families!
        if rs == 0:
            # Start near cube-jump K=n-1, r=n-2
            gens = [0] + [1 << b for b in range(n - 2)] + [(1 << (n - 1)) | (1 << b) for b in range(n - 1)]
        elif rs == 1:
            # Start with sparse weight-2 generators + 1 singleton
            gens = [0, 1] + [(1 << rng.randrange(n)) | (1 << rng.randrange(n)) for _ in range(6)]
        else:
            gens = [0] + rng.sample(range(1, N_sp), rng.choice([4, 5, 6, 7]))
        f = close_uc(gens, cap=800)
        if f is None or len(f) < 2: continue
        cur, _ = eval_pH_dec(f, n)
        for step in range(steps):
            ng = list(gens)
            r = rng.random()
            if r < 0.35 and len(ng) < 12:
                # Pick a random vector (biased toward low weight!)
                w = rng.choice([1, 2, 2, 3, 3, 4])
                x = 0
                for b in rng.sample(range(n), min(w, n)): x |= (1 << b)
                ng.append(x)
            elif r < 0.70 and len(ng) > 2:
                ng.pop(rng.randrange(len(ng)))
            else:
                # Flip 1 bit of a random generator
                idx = rng.randrange(len(ng))
                ng[idx] ^= (1 << rng.randrange(n))
            nf = close_uc(ng, cap=800)
            if nf is None or len(nf) < 2: continue
            ns, ps = eval_pH_dec(nf, n)
            T = 0.008 * (1.0 - step / steps) + 1e-5
            if ns < cur or rng.random() < math.exp((cur - ns) / T):
                gens = ng; f = nf; cur = ns
                if ns < global_best:
                    global_best = ns; global_wit = (len(nf), ps, list(ng))
    print(f"[HEAVY SA n={n:2d}] MIN pH_dec = {global_best:.8f} | |F|={global_wit[0]} | ps={np.round(global_wit[1][:8],4)}", flush=True)
    if global_best < 0.5 - 1e-6:
        print(f"   COUNTEREXAMPLE FOUND!! gens={global_wit[2]}", flush=True)

heavy_sa(6, restarts=6, steps=1500, seed=1)
heavy_sa(7, restarts=6, steps=1500, seed=2)
heavy_sa(8, restarts=6, steps=1500, seed=3)
heavy_sa(9, restarts=5, steps=1200, seed=4)
