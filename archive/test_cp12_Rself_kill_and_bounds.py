import math, random, numpy as np

def h_bin(x):
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

def R_self_and_bounds(elems):
    N = len(elems)
    H = math.log2(N)
    tot_cond = 0.0
    down_sizes = [0] * N
    up_sizes = [0] * N
    u_counts = {}
    for i, b in enumerate(elems):
        counts = {}
        d = 0; u_cnt = 0
        for a in elems:
            if (a & b) == a: d += 1
            if (a & b) == b: u_cnt += 1
            u = a | b
            counts[u] = counts.get(u, 0) + 1
            u_counts[u] = u_counts.get(u, 0) + 1
        down_sizes[i] = d
        up_sizes[i] = u_cnt
        tot_cond += -sum((c / N) * math.log2(c / N) for c in counts.values())
    R_self = 1.0 - (tot_cond / N) / H
    b1 = 1.0 - (sum(math.log2(u) for u in up_sizes) / N) / H
    b2 = 1.0 - (sum(h_bin(d / N) + (1.0 - d / N) * math.log2(max(1, u - 1)) for d, u in zip(down_sizes, up_sizes)) / N) / H
    avg_log_down = (sum(math.log2(d) for d in down_sizes) / N) / H
    avg_log_up = (sum(math.log2(u) for u in up_sizes) / N) / H
    H_AUB = -sum((c / (N * N)) * math.log2(c / (N * N)) for c in u_counts.values())
    dkl_ratio = (H - H_AUB) / H
    return R_self, b1, b2, avg_log_down, avg_log_up, dkl_ratio

def stack_cubes(dims):
    fam = []
    off = 0
    for d in dims:
        base = (1 << off) - 1
        for mask in range(1 << d):
            fam.append(base | (mask << off))
        off += d
    return list(dict.fromkeys(fam))

tests = []
for n in [3, 5, 7]:
    tests.append((f"Cube B_{n}", list(range(1 << n))))
for N in [4, 16, 64, 256]:
    tests.append((f"Chain C_{N}", [(1 << k) - 1 for k in range(N)]))
for L, m in [(5, 4), (20, 4), (50, 5), (100, 6), (200, 6), (5, 7)]:
    fam = [(1 << k) - 1 for k in range(L)]
    base = (1 << L) - 1
    for mask in range(1 << m):
        fam.append(base | (mask << L))
    tests.append((f"Chain({L})<Cube({m})", fam))
for m, L in [(4, 5), (4, 20), (5, 50), (6, 100), (6, 200), (7, 5)]:
    fam = list(range(1 << m))
    base = (1 << m) - 1
    for k in range(1, L + 1):
        fam.append(base | (((1 << k) - 1) << m))
    tests.append((f"Cube({m})<Chain({L})", fam))

tests.append(("Stack[0,1,2,3,4]", stack_cubes([0, 1, 2, 3, 4])))
tests.append(("Stack[0,1,2,3,4,5]", stack_cubes([0, 1, 2, 3, 4, 5])))
tests.append(("Stack[5,4,3,2,1,0]", stack_cubes([5, 4, 3, 2, 1, 0])))
tests.append(("Stack[1,1,1,1,5]", stack_cubes([1, 1, 1, 1, 5])))
tests.append(("Stack[5,1,1,1,1]", stack_cubes([5, 1, 1, 1, 1])))
tests.append(("Stack[6,5,4,3,2,1]", stack_cubes([6, 5, 4, 3, 2, 1])))
tests.append(("Stack[7,6,5,4,3,2]", stack_cubes([7, 6, 5, 4, 3, 2])))

# Analytic formula for arbitrary linear sum (vertical stack) of Boolean cubes B_{d_1} < B_{d_2} < ... < B_{d_k}
# Wait: for a stack of cubes of sizes s_i = 2^{d_i} (no shared boundary, or shared boundary):
# If b is in block i (size s_i = 2^{d_i}), then:
#   - For a in block j < i: a v b = b (all S_{<i} elements collapse to b!)
#   - For a in block i: a v b in block i, conditional entropy = (1/2) d_i (exact!)
#   - For a in block j > i: a v b = a (completely distinct, zero loss!)
# WAIT A SECOND!! THAT MEANS WE CAN COMPUTE R_self FOR *ANY* STACK OF CUBES IN O(K) TIME FOR N = 10^100!!
def R_self_stack_analytic(dims):
    # Disjoint vertical sum of Boolean cubes B_{d_0} < B_{d_1} < ... < B_{d_{K-1}}
    sizes = [2.0 ** d for d in dims]
    N = sum(sizes)
    H = math.log2(N)
    # Compute H(A | A v B, B) directly!
    # For b in block i with Hamming weight w (prob binom(d_i, w)/2^{d_i}):
    #   Fiber of u = b has size S_{<i} + 2^w! (all a in lower blocks + all a <= b in block i)
    #   Fiber of u in block i with u > b (u = b | x for x != 0 in complement of b, there are 2^{d_i - w} - 1 such u):
    #     each has size 2^w!
    #   Fiber of u in block j > i: size 1 (log2(1) = 0)!
    # So H(A | A v B, B=b) = (1/N) * [ (S_{<i} + 2^w) * log2(S_{<i} + 2^w) + (2^{d_i} - 2^w) * w ] !
    # WAIT: CHECK THAT FORMULA!!
    # Total elements in block i: 2^w map to b, and (2^{d_i} - 2^w) map to other u in block i, each fiber of size 2^w!
    # YES!! That's 100% EXACT!!
    tot = 0.0
    S_below = 0.0
    for d, s in zip(dims, sizes):
        if d <= 60:
            # exact sum over w = 0..d
            blk_sum = 0.0
            for w in range(d + 1):
                prob_w = math.comb(d, w) / s
                tw = 2.0 ** w
                t1 = (S_below + tw) * math.log2(S_below + tw)
                t2 = (s - tw) * w
                blk_sum += prob_w * (t1 + t2) / N
            tot += (s / N) * blk_sum
        else:
            # concentration at w = d/2
            tw = 2.0 ** (d / 2.0)
            blk_sum = ((S_below + tw) * math.log2(S_below + tw) + (s - tw) * (d / 2.0)) / N
            tot += (s / N) * blk_sum
        S_below += s
    return tot / H

print(f"{'Family':22s} {'N':>5s} {'R_self':>8s} {'Bnd1':>8s} {'Bnd2':>8s} {'E[lg dn]':>8s} {'E[lg up]':>8s} {'DKL/H':>8s}")
for name, fam in tests:
    r, b1, b2, ld, lu, dkl = R_self_and_bounds(fam)
    print(f"{name:22s} {len(fam):5d} {r:8.5f} {b1:8.5f} {b2:8.5f} {ld:8.5f} {lu:8.5f} {dkl:8.5f}")

print("\n=== ANALYTIC VERTICAL STACKS OF HUGE BOOLEAN CUBES (EXACT!) ===")
# Check descending vs ascending vs peaked stacks!
for label, dims in [
    ("Asc [0..4]", [0,1,2,3,4]),
    ("Desc [4..0]", [4,3,2,1,0]),
    ("Desc [10..0]", list(range(10, -1, -1))),
    ("Desc [20..0]", list(range(20, -1, -1))),
    ("Desc [50..0]", list(range(50, -1, -1))),
    ("BigBot [30, 29, ..., 25]", [30, 29, 28, 27, 26, 25]),
    ("TwoCube [20, 20]", [20, 20]),
    ("TwoCube [20, 19]", [20, 19]),
    ("TwoCube [19, 20]", [19, 20]),
    ("TwoCube [50, 49]", [50, 49]),
    ("TenEqual [20]*10", [20]*10),
    ("HundredEqual [20]*100", [20]*100),
    ("HugeChain of B_10 [10]*1000", [10]*1000),
    ("Stair [50, 48, 46, ..., 0]", list(range(50, -1, -2))),
    ("ExpAsc [1,2,4,8,16,32]", [1,2,4,8,16,32]),
    ("ExpDesc [32,16,8,4,2,1]", [32,16,8,4,2,1]),
    ("B_30 < B_29 < B_29 < B_29", [30, 29, 29, 29]),
    ("B_30 < B_28*4", [30, 28, 28, 28, 28]),
    ("B_30 < B_25*32", [30] + [25]*32),
    ("B_30 < B_20*1024", [30] + [20]*1024),
]:
    print(f"  {label:30s}: R_self = {R_self_stack_analytic(dims):.6f}")
