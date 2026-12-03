import math, random, time
import numpy as np

def h(x):
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

def D_func(x):
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return x * (1.0 - x) * math.log2((1.0 - x) / x)

def uc_closure(gens):
    F = set(gens)
    frontier = list(F)
    while frontier:
        a = frontier.pop()
        new = []
        for b in F:
            c = a | b
            if c not in F:
                new.append(c)
        for c in new:
            F.add(c)
            frontier.append(c)
    return list(F)

def eval_D_perm(F, perm):
    # Exact tree traversal along fixed permutation perm
    # Returns (D_pi, H_F, p_max)
    m = len(F)
    if m <= 1:
        return 0.0, 0.0, 1.0
    H = math.log2(m)
    # Use iterative bucket splitting (fast!)
    buckets = [F]
    D_total = 0.0
    for bit in perm:
        mask = 1 << bit
        next_buckets = []
        for B in buckets:
            nb = len(B)
            if nb <= 1:
                continue
            b1 = [x for x in B if x & mask]
            n1 = len(b1)
            if 0 < n1 < nb:
                x = n1 / nb
                D_total += (nb / m) * D_func(x)
                b0 = [x for x in B if not (x & mask)]
                if len(b0) > 1:
                    next_buckets.append(b0)
                if n1 > 1:
                    next_buckets.append(b1)
            else:
                next_buckets.append(B)
        buckets = next_buckets
        if not buckets:
            break
    return D_total, H

def marginals(F, n):
    m = len(F)
    ps = []
    for i in range(n):
        mask = 1 << i
        c = sum(1 for x in F if x & mask)
        ps.append(c / m)
    return ps

def eval_pi_desc_worst_and_best(F, n):
    """Evaluate D_{pi_desc}/H for descending-marginal permutation, testing tie-breaking!"""
    ps = marginals(F, n)
    pmax = max(ps)
    # Group tied marginals (exact rational counts)
    m = len(F)
    counts = [sum(1 for x in F if x & (1 << i)) for i in range(n)]
    groups = {}
    for i, c in enumerate(counts):
        groups.setdefault(c, []).append(i)
    sorted_keys = sorted(groups.keys(), reverse=True)
    # Default order
    perm_def = [i for k in sorted_keys for i in groups[k]]
    d_def, H = eval_D_perm(F, perm_def)
    if H == 0:
        return 0.0, 0.0, pmax, perm_def
    best_d = d_def
    worst_d = d_def
    worst_perm = perm_def
    # Random tie-breakings if there are ties
    has_ties = any(len(v) > 1 for v in groups.values())
    if has_ties:
        for _ in range(12):
            p_try = []
            for k in sorted_keys:
                g = list(groups[k])
                random.shuffle(g)
                p_try.extend(g)
            d_try, _ = eval_D_perm(F, p_try)
            if d_try > worst_d:
                worst_d = d_try
                worst_perm = p_try
            if d_try < best_d:
                best_d = d_try
    return worst_d / H, best_d / H, pmax, worst_perm

print("=== 1. Structured Adversaries: Non-distributive lattices, Projective-like, Tied-marginals, Glued Chains ===")
random.seed(42)

def test_family(name, F, n):
    w, b, pmax, _ = eval_pi_desc_worst_and_best(F, n)
    print(f"  {name:35s} | n={n:2d} |F|={len(F):5d} pmax={pmax:.4f} | worst_desc/H={w:+.6f} best_desc/H={b:+.6f}")
    return w

# M3 (diamond): {}, {0}, {1}, {2}, {0,1,2} -> n=3, all marginals tied at 2/5? Wait: {0,1,2} is union of any 2.
M3 = uc_closure([0, 1, 2, 4]) #Wait: 1|2=3! Not M3 as bitsets. Proper bitset rep of M3:
# In bitset rep of M3 (3 coatoms): {0,1}, {0,2}, {1,2}, {0,1,2}, {}? No: {0,1}|{0,2}={0,1,2}.
M3 = uc_closure([0, 0b011, 0b101, 0b110]) # {}, {0,1}, {0,2}, {1,2}, {0,1,2}: |F|=5, p=3/5
test_family("M3 (diamond)", M3, 3)

# M_k: k atoms, join of any two is top -> represented by (k-1)-subsets + empty + top
for k in [4, 5, 6, 8]:
    full = (1 << k) - 1
    gens = [0] + [full ^ (1 << i) for i in range(k)]
    Mk = uc_closure(gens)
    test_family(f"M_{k} (all marginals tied)", Mk, k)

# N5 (pentagon): {} < {0} < {0,1} < {0,1,2}, {} < {2} < {0,1,2} -> gens: 0, {0,1}? No: {0}|{2}={0,2}, wait:
# Proper bitset rep of N5: coatoms {0,1}, {2}, plus {0} below {0,1}? {0}|{2}={0,2} != {0,1,2}.
# Represent N5 by ideals of meet-irreducibles: 4 meet-irreducibles => n=4!
# Bottom=0000, a=0001, b=0011, c=1100, top=1111? No: a|c = 1101 != top!
# To have a|c = top AND a < b < top: a must cover all bits not in c!
# So c has bit 0, a has bits 1,2? Wait: if a=(0,1,0), b=(0,1,1), c=(1,0,1): a|c=111, b|c=111!
N5 = uc_closure([0, 0b010, 0b011, 0b101]) # 000, 010, 011, 101, 111 -> |F|=5!
test_family("N5 (pentagon)", N5, 3)

# Direct products and stacked products of N5 and M3, plus extra chains
# Stack N5 below Cube(b), or Cube(b) below M_k!
def stack_A_below_B(FA, na, FB, nb):
    # Elements: (a, 0) for a in FA, and (fullA, b) for b in FB
    fullA = (1 << na) - 1
    res = set(FA)
    for b in FB:
        res.add(fullA | (b << na))
    return list(res), na + nb

def cube(b):
    return list(range(1 << b))

def chain(L):
    return [(1 << k) - 1 for k in range(L + 1)]

F_sc, n_sc = stack_A_below_B(cube(4), 4, M3, 3)
test_family("Cube(4) below M3", F_sc, n_sc)

F_cs, n_cs = stack_A_below_B(M3, 3, cube(4), 4)
test_family("M3 below Cube(4)", F_cs, n_cs)

F_cc, n_cc = stack_A_below_B(cube(5), 5, chain(6), 6)
test_family("Cube(5) below Chain(6)", F_cc, n_cc)

F_chc, n_chc = stack_A_below_B(chain(6), 6, cube(5), 5)
test_family("Chain(6) below Cube(5)", F_chc, n_chc)

# Fano plane (7 points, 7 lines -> complements of lines are 4-sets, union of any two distinct 4-sets?)
# Wait: two distinct lines intersect in 1 point, so their complements have union of size 6!
lines = [(0,1,3),(1,2,4),(2,3,5),(3,4,6),(4,5,0),(5,6,1),(6,0,2)]
full7 = (1 << 7) - 1
fano_gens = [0] + [sum(1 << i for i in L) for L in lines]
F_fano = uc_closure(fano_gens)
test_family("Fano lines UC hull", F_fano, 7)

# Kneser / Johnson / Sparse random gens for n=8..12
print("\n=== 2. Large-n Random & Heavy Adversarial SA for D_{pi_desc}/H (n=8, 9, 10, 12) ===")
for n in [8, 9, 10, 12]:
    max_w = -1e9
    max_b = -1e9
    best_info = None
    t0 = time.time()
    # 250 random UC families with varied generator sizes & densities
    for trial in range(250):
        k_gens = random.randint(3, min(10, n + 2))
        p_bit = random.choice([0.15, 0.25, 0.35, 0.5, 0.65])
        gens = [0] if random.random() < 0.7 else []
        for _ in range(k_gens):
            g = 0
            for b in range(n):
                if random.random() < p_bit:
                    g |= (1 << b)
            gens.append(g)
        F = uc_closure(gens)
        if len(F) > 2048 or len(F) < 3:
            continue
        w, b, pmax, _ = eval_pi_desc_worst_and_best(F, n)
        if w > max_w:
            max_w = w
            best_info = (len(F), pmax, w, b, sorted(set(gens))[:8])
        if b > max_b:
            max_b = b
    print(f"  Random n={n:2d} (250 trials, {time.time()-t0:.1f}s): max_worst_desc/H={max_w:+.6f}, max_best_desc/H={max_b:+.6f}, info={best_info}")

# Targeted Simulated Annealing trying to MAXIMIZE worst_desc/H for n=6, 8, 10
print("\n=== 3. Targeted Adversarial SA Maximizing D_{pi_desc}/H (n=6, 8, 10) ===")
for n, n_restarts, n_steps, max_sz in [(6, 40, 400, 64), (8, 30, 350, 256), (10, 20, 250, 512)]:
    global_max_w = -1e9
    global_max_b = -1e9
    best_rec = None
    t0 = time.time()
    for r in range(n_restarts):
        k_gens = random.randint(3, min(9, n + 1))
        gens = [0] + [random.randint(1, (1 << n) - 1) for _ in range(k_gens)]
        F = uc_closure(gens)
        while len(F) > max_sz or len(F) < 3:
            gens = [0] + [random.randint(1, (1 << n) - 1) & random.randint(1, (1 << n) - 1) for _ in range(k_gens)]
            F = uc_closure(gens)
        cur_w, cur_b, cur_pmax, _ = eval_pi_desc_worst_and_best(F, n)
        if cur_w > global_max_w:
            global_max_w, best_rec = cur_w, (len(F), cur_pmax, cur_w, cur_b, list(gens))
        if cur_b > global_max_b:
            global_max_b = cur_b
        for step in range(n_steps):
            T = 0.05 * ((0.0005 / 0.05) ** (step / n_steps))
            ngens = list(gens)
            op = random.random()
            if op < 0.45 and len(ngens) > 2:
                idx = random.randrange(len(ngens))
                bit = 1 << random.randrange(n)
                ngens[idx] ^= bit
            elif op < 0.75 and len(ngens) < 12:
                ngens.append(random.randint(0, (1 << n) - 1))
            elif len(ngens) > 3:
                ngens.pop(random.randrange(len(ngens)))
            nF = uc_closure(ngens)
            if len(nF) > max_sz or len(nF) < 3:
                continue
            nw, nb, npmax, _ = eval_pi_desc_worst_and_best(nF, n)
            if nw > global_max_w:
                global_max_w = nw
                best_rec = (len(nF), npmax, nw, nb, list(ngens))
            if nb > global_max_b:
                global_max_b = nb
            if nw >= cur_w or random.random() < math.exp((nw - cur_w) / T):
                gens, cur_w = ngens, nw
    print(f"  SA n={n:2d} ({n_restarts}x{n_steps}, {time.time()-t0:.1f}s): MAX worst_desc/H={global_max_w:+.6f}, MAX best_desc/H={global_max_b:+.6f} | best={best_rec}")
