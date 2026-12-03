import math, random
import numpy as np

def D(x):
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return x * (1.0 - x) * math.log2((1.0 - x) / x)

def exact_avg_D(F, n):
    m = len(F)
    if m <= 1: return 0.0
    H = math.log2(m)
    memo = {}
    def rec(sub):
        k = len(sub)
        if k <= 1: return 0.0
        or_m = 0; and_m = (1 << n) - 1
        for x in sub:
            or_m |= x; and_m &= x
        diff = or_m ^ and_m
        if diff == 0: return 0.0
        if sub in memo: return memo[sub]
        v = diff; tot = 0.0; cnt = 0
        while v:
            lsb = v & -v; v ^= lsb; cnt += 1
            s0 = tuple(x for x in sub if not (x & lsb))
            s1 = tuple(x for x in sub if (x & lsb))
            p = len(s1) / k
            tot += D(p) + (1.0 - p) * rec(s0) + p * rec(s1)
        res = tot / cnt
        memo[sub] = res
        return res
    return rec(tuple(sorted(F))) / H

def mc_avg_D(F, n, trials=1500, seed=42):
    rng = random.Random(seed)
    m = len(F); H = math.log2(m)
    bits = list(range(n))
    tot_all = 0.0
    for _ in range(trials):
        rng.shuffle(bits)
        buckets = [F]; tot = 0.0
        for b in bits:
            mask = 1 << b; nb_list = []
            for B in buckets:
                nb = len(B)
                if nb <= 1: continue
                b1 = [x for x in B if x & mask]; n1 = len(b1)
                if 0 < n1 < nb:
                    tot += (nb / m) * D(n1 / nb)
                    b0 = [x for x in B if not (x & mask)]
                    if len(b0) > 1: nb_list.append(b0)
                    if n1 > 1: nb_list.append(b1)
                else:
                    nb_list.append(B)
            buckets = nb_list
            if not buckets: break
        tot_all += tot
    return (tot_all / trials) / H

def collapse_to_separating(F, n):
    # Collapse duplicate & constant coordinates!
    m = len(F)
    seen = {}
    keep_bits = []
    for i in range(n):
        col = tuple((x >> i) & 1 for x in F)
        if all(c == 0 for c in col) or all(c == 1 for c in col):
            continue
        if col not in seen:
            seen[col] = len(keep_bits)
            keep_bits.append(i)
    n_new = len(keep_bits)
    F_new = []
    for x in F:
        y = 0
        for j, i in enumerate(keep_bits):
            if x & (1 << i):
                y |= (1 << j)
        F_new.append(y)
    return sorted(set(F_new)), n_new

def uc_closure(gens):
    S = set(gens)
    changed = True
    while changed:
        changed = False
        cur = list(S)
        for x in cur:
            for y in cur:
                u = x | y
                if u not in S:
                    S.add(u)
                    changed = True
    return sorted(S)

# ======================================================================
# 1. Test G_{T,K} (which broke pi_desc!) under uniform random perm!
# ======================================================================
print("=== 1. Check G_{T,K} (pi_desc killer) under avg_D ===")
def build_GTK(T, K):
    # Bits:
    #   Chain bits: T*K bits (k=0..K-1, t=0..T-1)
    #   Z bits: (T-1)*K bits (b=0..T-2, k=0..K-1)
    #   S bit: 1 bit
    n_chain = T * K
    n_z = (T - 1) * K
    n = n_chain + n_z + 1
    S_bit = 1 << (n_chain + n_z)
    F = set()
    # Bottom: Chain(T)^K, Z=0, S=0
    # Chain(T) values: 0, 1, 3, ..., (1<<T)-1 (bit 0 >= bit 1 >= ... >= bit T-1)
    cvals = [(1 << r) - 1 for r in range(T + 1)]
    bot = [0]
    for k in range(K):
        nxt = []
        for base in bot:
            for cv in cvals:
                nxt.append(base | (cv << (k * T)))
        bot = nxt
    for x in bot:
        F.add(x)
    # Top: for s in 0..T-1:
    #   on each copy k, bits 0..s free, bits s+1..T-1 all-1? Wait:
    #   Check UC: bottom has bit 0 >= bit 1 >= ... >= bit T-1.
    #   Wait: in test_cp18_gtk_and_u34_audit.py, Chain(T) had bit T-1 >= ... >= bit 0 or bit 0 >= ... >= bit T-1.
    #   If bottom has bit 0..r-1 = 1 and r..T-1 = 0, then top level s having bits 0..s all-1 and s+1..T-1 free?
    #   No, bottom OR top: if top has bits 0..s = 1 and s+1..T-1 free, then ANY bottom OR top has bits 0..s = 1 and s+1..T-1 arbitrary => IN TOP!
    #   Let's use that exact valid UC top:
    for s in range(T):
        # bits 0..s of every copy k are 1 (Wait: s=0 means bit 0 is 1? No, for s=0 we want 0 bits forced to 1? Then bottom has bits 0..T-1 arbitrary, union with free bits stays in top!)
        # Actually: if top has bits 0..s-1 forced 1 and bits s..T-1 free:
        #   Number of free chain bits = (T - s) * K
        #   Number of free Z bits = s * K (blocks 0..s-1 free, blocks s..T-2 all-1? Wait: bottom has Z=0, so top union bottom has same Z as top!
        #   To make top union top closed: if s1 < s2:
        #     chain of s1 has 0..s1-1 = 1, s1..T-1 free; chain of s2 has 0..s2-1 = 1, s2..T-1 free => union has 0..s2-1 = 1, s2..T-1 free (matches s2!).
        #     So Z of s1 | Z of s2 must lie in Z of s2! So Z of s2 must have MORE 1s or MORE free bits...
        #     If Z of s has blocks 0..s-1 = 1 and blocks s..T-2 free -> then Z_s1 | Z_s2 has blocks 0..s2-1 = 1 and s2..T-2 free (matches s2!!).
        #     Size of level s: free chain bits = (T-s)*K, free Z bits = (T-1-s)*K? No, wait:
        #     We want SAME size per level: chain has s*K free and (T-s)*K forced-1; Z has (T-1-s)*K forced-1 and s*K... wait:
        #     If chain has 0..s-1 free, s..T-1 = 1 (so union with s2>s1 has s2..T-1 = 1, 0..s2-1 free -> matches s2? Wait: s1 has s1..T-1 = 1, which is MORE 1s than s2! So union matches s1 (smaller s)!).
        #     Then Z of s1 | Z of s2 must match Z of s1 -> Z of s has blocks 0..s-1 free, s..T-2 = 1? No, then s1 has MORE 1s in Z too, matching s1!!
        #     Wait: free bits of level s = s*K + (T-1-s)*K = (T-1)*K if chain has s*K free and Z has (T-1-s)*K free!
        #     Check union of s1 < s2:
        #       chain: s1 has bits 0..s1-1 free, s1..T-1 = 1. s2 has 0..s2-1 free, s2..T-1 = 1.
        #       Union has bits s1..T-1 = 1 and 0..s1-1 free => MATCHES s1!
        #       Z: we need Z_s1 | Z_s2 in Z_s1!
        #       Let Z_s have blocks 0..s-1 = 1 and blocks s..T-2 free!
        #       Then for s1 < s2, Z_s2 has blocks 0..s2-1 = 1 (includes 0..s1-1 = 1!), and blocks s1..T-2 arbitrary -> Z_s1 | Z_s2 has blocks 0..s1-1 = 1 and blocks s1..T-2 arbitrary => IN Z_s1!!
        #       AND count free bits of level s: chain has s*K free, Z has (T-1-s)*K free => total = (T-1)*K free bits!
        #       AND check bottom | top(s): bottom has Z=0, chain arbitrary -> union with top(s) still has chain bits s..T-1 = 1 and Z = Z_top(s) => IN top(s)!!
        #   GENIUS! Verify UC!
        # Enumerate level s:
        free_c = [k * T + t for k in range(K) for t in range(s)]
        one_c  = [k * T + t for k in range(K) for t in range(s, T)]
        one_z  = [n_chain + b * K + k for b in range(s) for k in range(K)]
        free_z = [n_chain + b * K + k for b in range(s, T - 1) for k in range(K)]
        base_mask = S_bit
        for idx in one_c + one_z: base_mask |= (1 << idx)
        free_all = free_c + free_z
        for sub in range(1 << len(free_all)):
            m = base_mask
            for j, idx in enumerate(free_all):
                if sub & (1 << j): m |= (1 << idx)
            F.add(m)
    F = sorted(F)
    # Check UC on small
    if len(F) <= 100:
        Sset = set(F)
        assert all((x | y) in Sset for x in F for y in F), "Not UC!"
    return F, n

for T, K in [(3, 1), (4, 1), (5, 1), (3, 2)]:
    F, n = build_GTK(T, K)
    F_sep, n_sep = collapse_to_separating(F, n)
    val = exact_avg_D(F_sep, n_sep) if len(F_sep) <= 35 else mc_avg_D(F_sep, n_sep, trials=1500)
    print(f"  G_({T},{K}): n={n} (sep {n_sep}), |F|={len(F_sep)}, avgD/H = {val:+.5f}")

# ======================================================================
# 2. Test Product-Cube-Chain Recursive Tower:
#    F_0 = Cube(a0)
#    F_t = (F_{t-1} x Cube(c)) < Chain(M_t)
# ======================================================================
print("\n=== 2. Product-Cube-Chain Recursive Tower ===")
def build_tower(a0, steps):
    # steps: list of (c, M)
    F = list(range(1 << a0))
    n = a0
    for c, M in steps:
        # F <- F x Cube(c)
        if c > 0:
            F2 = []
            for x in F:
                for y in range(1 << c):
                    F2.append(x | (y << n))
            F = F2
            n += c
        # F <- F < Chain(M)
        full = (1 << n) - 1
        for k in range(1, M + 1):
            F.append(full | (((1 << k) - 1) << n))
        n += M
    return F, n

for name, a0, steps in [
    ("Base Cube(4)<Ch(8) -> xCube(1)<Ch(24)", 4, [(0, 8), (1, 24)]),
    ("3-lvl: C(3)<Ch(6) -> xC(1)<Ch(16) -> xC(1)<Ch(40)", 3, [(0, 6), (1, 16), (1, 40)]),
    ("4-lvl: C(2)<Ch(3) -> xC(1)<Ch(8) -> xC(1)<Ch(20) -> xC(1)<Ch(50)", 2, [(0, 3), (1, 8), (1, 20), (1, 50)]),
    ("3-lvl high-M: C(4)<Ch(12) -> xC(2)<Ch(60) -> xC(2)<Ch(300)", 4, [(0, 12), (2, 60), (2, 300)]),
]:
    F, n = build_tower(a0, steps)
    val = mc_avg_D(F, n, trials=1000)
    print(f"  {name}: n={n}, |F|={len(F)}, avgD/H = {val:+.5f}")

# ======================================================================
# 3. NUCLEAR SA over ARBITRARY (non-distributive!) SEPARATING UC families!
#    For n = 5, 6, 7, 8, 9, 10: optimize avgD/H via SA over generator sets!
# ======================================================================
print("\n=== 3. Nuclear SA over Arbitrary Separating UC Families (n=5..10) ===")
def sa_separating_avgD(n, restarts=25, steps=300, seed=123):
    rng = random.Random(seed)
    best_val = -1.0
    best_F = None
    best_nsep = 0
    for r in range(restarts):
        # Start from small random generator set (size 3..n+2) + 0
        k_init = rng.randint(3, n + 2)
        gens = {0}
        while len(gens) < k_init:
            # Bias toward sparse or dense? Mix both!
            if r % 3 == 0:
                # sparse
                x = 0
                for _ in range(rng.randint(1, 3)):
                    x |= (1 << rng.randrange(n))
            elif r % 3 == 1:
                # chain-like + cube
                x = rng.randrange(1, 1 << n)
            else:
                # dense
                x = ((1 << n) - 1) ^ (1 << rng.randrange(n))
                if rng.random() < 0.5: x ^= (1 << rng.randrange(n))
            gens.add(x)
        F = uc_closure(gens)
        if len(F) > 120: continue
        F_sep, n_sep = collapse_to_separating(F, n)
        if len(F_sep) <= 2 or n_sep == 0: continue
        cur_val = exact_avg_D(F_sep, n_sep) if len(F_sep) <= 32 else mc_avg_D(F_sep, n_sep, trials=200, seed=r)
        cur_gens = set(gens)
        for st in range(steps):
            T = 0.03 * (0.05 ** (st / steps))
            cand_gens = set(cur_gens)
            op = rng.random()
            if op < 0.45 and len(cand_gens) > 2:
                # remove a non-zero generator (or from F)
                rem = rng.choice([g for g in cand_gens if g != 0])
                cand_gens.remove(rem)
            elif op < 0.90:
                # add a new element (maybe flipping 1 bit from an existing element or random)
                if rng.random() < 0.5:
                    base = rng.choice(list(cand_gens))
                    cand_gens.add(base ^ (1 << rng.randrange(n)))
                else:
                    cand_gens.add(rng.randrange(1, 1 << n))
            else:
                # replace one
                if len(cand_gens) > 2:
                    rem = rng.choice([g for g in cand_gens if g != 0])
                    cand_gens.remove(rem)
                    cand_gens.add(rem ^ (1 << rng.randrange(n)))
            F_c = uc_closure(cand_gens)
            if len(F_c) > 96 or len(F_c) <= 2: continue
            F_cs, n_cs = collapse_to_separating(F_c, n)
            if len(F_cs) <= 2 or n_cs == 0: continue
            val_c = exact_avg_D(F_cs, n_cs) if len(F_cs) <= 32 else mc_avg_D(F_cs, n_cs, trials=150, seed=st)
            if val_c > cur_val or rng.random() < math.exp((val_c - cur_val) / T):
                cur_val = val_c
                cur_gens = cand_gens
                if val_c > best_val:
                    # Re-evaluate accurately!
                    acc = exact_avg_D(F_cs, n_cs) if len(F_cs) <= 45 else mc_avg_D(F_cs, n_cs, trials=1500, seed=999)
                    if acc > best_val:
                        best_val = acc
                        best_F = F_cs
                        best_nsep = n_cs
    return best_val, best_F, best_nsep

for n in [5, 6, 7, 8, 9, 10]:
    val, F_b, ns = sa_separating_avgD(n, restarts=20, steps=220, seed=100 + n)
    pmax = max(sum(1 for x in F_b if x & (1 << i)) for i in range(ns)) / len(F_b)
    print(f"  SA n={n:2d}: max avgD/H = {val:+.6f}  (n_sep={ns}, |F|={len(F_b)}, p_max={pmax:.4f})")
