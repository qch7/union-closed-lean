import math, random, numpy as np

def sub_H_fast(elems, mask):
    counts = {}
    for e in elems:
        p = e & mask
        counts[p] = counts.get(p, 0) + 1
    N = len(elems)
    return -sum((c / N) * math.log2(c / N) for c in counts.values())

def chain_H(elems, order):
    m = 0; prev = 0.0; out = []
    for b in order:
        m |= (1 << b)
        cur = sub_H_fast(elems, m)
        out.append(cur - prev)
        prev = cur
    return out

def pH_dec(elems, n):
    N = len(elems)
    if N <= 1: return 1.0, [], []
    ps = [sum(1 for e in elems if (e >> b) & 1) / N for b in range(n)]
    order = sorted(range(n), key=lambda b: -ps[b])
    hs = chain_H(elems, order)
    H = math.log2(N)
    return sum(hs[i] * ps[order[i]] for i in range(n)) / H, [ps[b] for b in order], order

def close_uc(gens, cap=4096):
    s = set(gens); lst = list(s); idx = 0
    while idx < len(lst):
        a = lst[idx]
        for j in range(idx + 1):
            u = a | lst[j]
            if u not in s:
                s.add(u); lst.append(u)
                if len(lst) > cap: return None
        idx += 1
    return tuple(lst)

# ==============================================================================
# TEST 1: CHAIN-REVERSAL & EXTREME ANTI-CORRELATED SPLITS F = (0 x F0) U (1 x F1)
# ==============================================================================
print("=== TEST 1: CHAIN REVERSAL & EXTREME SPLITS ===")
# Try F0 = chain on m bits: 0, 1, 3, 7, ..., 2^m - 1 (bit 0 highest p=m/(m+1), bit m-1 lowest p=1/(m+1))
# Note: any F1 closed under union with F0 must be closed under OR with (2^k - 1) for k=1..m.
for m in [4, 5, 6, 7, 8]:
    F0 = [(1 << k) - 1 for k in range(m + 1)]
    # Build F1 with bit m-1 = 1 (the LOWEST bit of F0!) and free bits on 0..m-2?
    # Wait: if bit m-1 = 1 in F1, we can put ANY subset of 0..m-2 as long as it's closed under OR with (2^k-1)!
    # E.g. F1 = all sets with bit m-1 = 1 and bits 0..m-2 forming a UC family closed under OR with (2^k-1).
    # Smallest such F1: start from any generator g with bit m-1 = 1, close under F0 U F1!
    for r in range(1, m):
        # Set bits r..m-1 to 1, bits 0..r-1 free cube {0,1}^r!
        hi_mask = ((1 << m) - 1) ^ ((1 << r) - 1)
        F1 = [hi_mask | x for x in range(1 << r)]
        fam = F0 + [(1 << m) | y for y in F1]
        val, ps, _ = pH_dec(fam, m + 1)
        if val < 0.52:
            print(f"  Chain-Rev m={m} r={r}: |F0|={len(F0)} |F1|={len(F1)} pH_dec={val:.6f} p={[round(x,3) for x in ps[:6]]}")

# Also test: F0 = chain on m bits, F1 = reverse-biased UC family on m bits + F0 closure!
# Even more general: F = (0 x F0) U (1 x F1) where F0 has MANY low-p bits and F1 has DIFFERENT high-p bits!
# Take F0 = {0} U ({a} x {0,1}^K) (1 high bit a, K low bits C with p ~ 0.5)
# Wait: what if we take F = {0} U (bit0=1, A=1, B=cube) U ... (already block-cube -> proved >= 0.5!)

# ==============================================================================
# TEST 2: DIRECT SA ATTACK ON CROSS-REIMER CR(F0, F1)/H(F0) AND EXCESS(F1)/H1!
# ==============================================================================
print("\n=== TEST 2: DIRECT SA ATTACK ON CR(F0, F1)/H(F0) & PREFIX-REIMER ===")
rng = random.Random(2026)

min_cr_dec = 9.0; wit_cr = None
min_ex1_dec = 9.0; wit_ex1 = None
min_prefix_reimer = 9.0; wit_pr = None

for n in [5, 6, 7, 8]:
    for r in range(25):
        gens = [0] + rng.sample(range(1, 1 << n), rng.randint(3, min(10, n + 3)))
        fam = close_uc(gens, cap=1024)
        if fam is None or len(fam) < 4: continue

        def eval_all(f):
            N = len(f)
            ps = [sum(1 for e in f if (e >> b) & 1) / N for b in range(n)]
            order = sorted(range(n), key=lambda b: -ps[b])
            # Check prefix Reimer: min_{k=1..n} (sum_{j<=k} p_{order[j]}) / (0.5 * H(A_{<=k}))
            m_mask = 0; p_sum = 0.0; worst_pr = 9.0
            for k_idx, b in enumerate(order):
                m_mask |= (1 << b)
                p_sum += ps[b]
                Hk = sub_H_fast(f, m_mask)
                if Hk > 1e-9:
                    pr = p_sum / (0.5 * Hk)
                    if pr < worst_pr: worst_pr = pr
            # Split on top bit b0 = order[0]
            b0 = order[0]
            F0 = [e for e in f if not ((e >> b0) & 1)]
            F1 = [e for e in f if ((e >> b0) & 1)]
            if len(F0) < 2 or len(F1) < 2:
                return 9.0, 9.0, worst_pr, None
            rest = order[1:]
            H0 = math.log2(len(F0)); H1 = math.log2(len(F1))
            p0 = [sum(1 for e in F0 if (e >> b) & 1) / len(F0) for b in rest]
            p1 = [sum(1 for e in F1 if (e >> b) & 1) / len(F1) for b in rest]
            h0 = chain_H(F0, rest); h1 = chain_H(F1, rest)
            cr = sum(h0[i]*p1[i] + h1[i]*p0[i] for i in range(n - 1)) / H0
            ex1 = sum(h1[i]*(p1[i] - 0.5) for i in range(n - 1)) / H1
            return cr, ex1, worst_pr, (len(F0), len(F1), round(ps[b0], 4), [round(ps[b], 3) for b in order[:6]])

        cur_cr, cur_ex1, cur_pr, info = eval_all(fam)
        if cur_cr < min_cr_dec: min_cr_dec = cur_cr; wit_cr = (n, cur_cr, info)
        if cur_ex1 < min_ex1_dec: min_ex1_dec = cur_ex1; wit_ex1 = (n, cur_ex1, info)
        if cur_pr < min_prefix_reimer: min_prefix_reimer = cur_pr; wit_pr = (n, cur_pr, info)

        # Target alternating: minimize CR or ex1!
        target_mode = r % 2
        cur_obj = cur_cr if target_mode == 0 else cur_ex1
        for s in range(250):
            T = 0.02 * (0.01 ** (s / 250))
            ng = list(gens)
            op = rng.random()
            if op < 0.35 and len(ng) < 14:
                x = rng.randint(1, (1 << n) - 1)
                if x not in ng: ng.append(x)
            elif op < 0.65 and len(ng) > 3:
                ng.pop(rng.randint(1, len(ng) - 1))
            else:
                idx = rng.randint(1, len(ng) - 1)
                nx = ng[idx] ^ (1 << rng.randint(0, n - 1))
                if nx > 0 and nx not in ng: ng[idx] = nx
            nfam = close_uc(ng, cap=1024)
            if nfam is None or len(nfam) < 4: continue
            ncr, nex1, npr, ninfo = eval_all(nfam)
            if ncr < min_cr_dec: min_cr_dec = ncr; wit_cr = (n, ncr, ninfo)
            if nex1 < min_ex1_dec: min_ex1_dec = nex1; wit_ex1 = (n, nex1, ninfo)
            if npr < min_prefix_reimer: min_prefix_reimer = npr; wit_pr = (n, npr, ninfo)
            nobj = ncr if target_mode == 0 else nex1
            if nobj < cur_obj or rng.random() < math.exp((cur_obj - nobj) / max(T, 1e-9)):
                gens = ng; fam = nfam; cur_obj = nobj

print(f"  SA MIN CR(F0, F1) / H(F0) in dec-p(F) order  = {min_cr_dec:.6f} | wit={wit_cr}")
print(f"  SA MIN Excess(F1) / H(F1) in dec-p(F) order  = {min_ex1_dec:.6f} | wit={wit_ex1}")
print(f"  SA MIN Prefix-Reimer (sum_k p / 0.5 H_k)     = {min_prefix_reimer:.6f} | wit={wit_pr}")

# ==============================================================================
# TEST 3: CHECK EXTREME LOW-pH_dec FAMILIES WITH BIG GAP (p_1 close to 0.5, many low-p bits!)
#         Specifically try to build F with p_1 = 0.5 + eps and many bits with p < 0.5!
# ==============================================================================
print("\n=== TEST 3: DIRECT SEARCH FOR p_1 CLOSE TO 0.5 WITH LOW p_j < 0.5 ===")
# Objective: minimize (p_1 - 0.5) / max(1e-6, sum_{j: p_j < 0.5} (0.5 - p_j))
best_pH = 9.0; wit_pH = None
best_ratio = 9.0; wit_rat = None
for n in [6, 7, 8, 9, 10]:
    for r in range(25):
        gens = [0] + rng.sample(range(1, 1 << n), rng.randint(4, min(14, n + 4)))
        fam = close_uc(gens, cap=1024)
        if fam is None or len(fam) < 6: continue
        def eval_gap(f):
            N = len(f)
            ps = [sum(1 for e in f if (e >> b) & 1) / N for b in range(n)]
            order = sorted(range(n), key=lambda b: -ps[b])
            hs = chain_H(f, order)
            H = math.log2(N)
            pH = sum(hs[i] * ps[order[i]] for i in range(n)) / H
            pos = sum(hs[i] * max(0.0, ps[order[i]] - 0.5) for i in range(n))
            neg = sum(hs[i] * max(0.0, 0.5 - ps[order[i]]) for i in range(n))
            rat = pos / neg if neg > 1e-9 else 99.0
            return pH, rat, [round(ps[b], 4) for b in order[:7]], [round(x, 3) for x in hs[:7]]
        cpH, crat, cps, chs = eval_gap(fam)
        if crat < best_ratio: best_ratio = crat; wit_rat = (n, len(fam), cpH, crat, cps, chs)
        if cpH < best_pH and crat < 50: best_pH = cpH; wit_pH = (n, len(fam), cpH, crat, cps, chs)
        for s in range(300):
            T = 0.05 * (0.01 ** (s / 300))
            ng = list(gens)
            op = rng.random()
            if op < 0.35 and len(ng) < 16:
                x = rng.randint(1, (1 << n) - 1)
                if x not in ng: ng.append(x)
            elif op < 0.65 and len(ng) > 3:
                ng.pop(rng.randint(1, len(ng) - 1))
            else:
                idx = rng.randint(1, len(ng) - 1)
                nx = ng[idx] ^ (1 << rng.randint(0, n - 1))
                if nx > 0 and nx not in ng: ng[idx] = nx
            nfam = close_uc(ng, cap=1024)
            if nfam is None or len(nfam) < 6: continue
            npH, nrat, nps, nhs = eval_gap(nfam)
            if nrat < best_ratio: best_ratio = nrat; wit_rat = (n, len(nfam), npH, nrat, nps, nhs)
            if npH < best_pH and nrat < 50: best_pH = npH; wit_pH = (n, len(nfam), npH, nrat, nps, nhs)
            # Minimize log(rat) directly!
            sc = math.log(min(crat, 100.0)); sn = math.log(min(nrat, 100.0))
            if sn < sc or rng.random() < math.exp((sc - sn) / max(T, 1e-9)):
                gens = ng; fam = nfam; crat = nrat; cpH = npH

print(f"  MIN (pos_excess / neg_deficit) across n=6..10 = {best_ratio:.6f} (must be >= 1.000 for H-P^dec!)")
print(f"    wit_rat = {wit_rat}")
print(f"  MIN non-trivial pH_dec = {best_pH:.6f} | wit={wit_pH}")
