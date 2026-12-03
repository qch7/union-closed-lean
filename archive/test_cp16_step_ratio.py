import math, numpy as np

def D_s(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return x * (1.0 - x) * math.log2((1.0 - x) / x)

def h_s(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

# Test our theoretical adversary: M fibers indexed by prefix bits z_1..z_M (or log M bits)!
# Wait: to make a SINGLE union-closed family F with M fibers F_1..F_M:
# Let prefix bits be z_1..z_M. Fiber a has z_a = 1 and all other z_b = 0?
# Wait: then union of fiber a and fiber b has z_a=1, z_b=1!
# So let's close under union!
# On remaining coordinates 1..M (or 1..M plus tail bits):
# Suppose for each a in 0..M-1, we have generator G_a with z_a=1, coord a=1 (or two sets: z_a=1 with a=0 and z_a=1 with a=1),
# plus "tail" sets with z_a=1 and coord j=1 (for j != a) with tiny frequency eps!
# Wait: if we want coord j != a to have tiny frequency eps inside fiber F_a, we need |F_a| to be HUGE (size ~ 1/eps)
# while only 1 set in F_a has coord j = 1!
# How can |F_a| be HUGE? Put a Cube(b) of size 2^b inside F_a!
# Let's build this EXPLICITLY for M = 4, b = 3 (or general M, b) and check min_j E[D(X_j | z)] / E[h(X_j | z)]!!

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
    best_rat = 999.0; best_j = -1; best_D = 0.0; best_H = 0.0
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
                best_rat = rat; best_j = j; best_D = ED; best_H = EH
    return best_rat, best_j, best_D, best_H

# Construction 1: M=3 prefix bits (0,1,2) + 3 target bits (3,4,5).
# Wait: try SA directly over UC families F (n=8, 9, 10) AND prefix subset S to MAXIMIZE min_{j not in S} E[D(X_j|U_S)] / E[h(X_j|U_S)]!
rng = np.random.default_rng(2026)
print("=== SA ATTACK ON STEP-k RATIO: max_{F UC, S} min_{j not in S} E[D(X_j|U_S)] / E[h(X_j|U_S)] ===", flush=True)
for n in [6, 7, 8]:
    best_overall = -99.0; best_info = None
    for trial in range(400):
        k_gen = int(rng.integers(3, n + 4))
        gens = [0] + [int(rng.integers(1, 1 << n)) for _ in range(k_gen)]
        F = closure(gens)
        if len(F) < 4 or len(F) > 256: continue
        # Check random prefix subsets S
        for _ in range(15):
            sz = int(rng.integers(0, n - 1))
            S_bits = rng.choice(n, size=sz, replace=False)
            pmask = sum(1 << int(b) for b in S_bits)
            rem = [b for b in range(n) if not ((pmask >> b) & 1)]
            rat, bj, eD, eH = check_step_ratio(F, pmask, rem)
            if rat < 900 and rat > best_overall:
                best_overall = rat
                best_info = (len(F), sz, rat, eD, eH)
    print(f"  n={n}: max over 6000 random (F, S) of min_j E[D]/E[h] = {best_overall:+.6f} | info={best_info}", flush=True)

# Now try an EXPLICIT adversarial construction for M fibers:
# Ground set: prefix bits 0..M-1; target bits M..2M-1.
# Take ALL upper sets on prefix bits? No, just take M minimal prefix vectors e_a (a=0..M-1),
# plus the TOP prefix vector 1_M!
# Wait: for any a != b, e_a | e_b = {a, b}. If we put ALL sets with >= 2 prefix bits equal to ALL-1s on target bits,
# then those upper fibers have H=0 (deterministic 1s!) -> they don't pollute E[D] or E[h] AT ALL!!
# WAIT A SECOND!! CHECK THAT!!
# In fiber z = e_a (only prefix bit a is 1):
#   Can we have target bit a be 0 or 1 (prob 0.5? No, prob 0.382!), AND target bits j != a have prob eps?!
#   CHECK UNION CLOSURE INSIDE FIBER e_a!!
#   If fiber e_a has a set with target bit j = 1, and another set with target bit k = 1, their union is STILL in fiber e_a!
#   So fiber e_a ITSELF must be union-closed!!
#   AND to make target bits j != a have prob eps inside fiber e_a, we put a Chain or Cube?
#   Wait: if we put a Cube(b) on EXTRA bits, those extra bits are ALSO in rem_bits -> we could just pick an extra bit (D=0)!
#   SO YOU CANNOT HAVE EXTRA BITS WITH D=0!!
#   Every bit in fiber e_a MUST either be a target bit (j in 0..M-1) or constant!
#   WAIT A SECOND!!
#   ON ONLY THE M TARGET BITS {0..M-1}, HOW CAN YOU MAKE A UNION-CLOSED FAMILY F_a WHERE:
#     - bit a has p_a = 0.5 (or 0.382), AND
#     - ALL OTHER M-1 bits j != a have TINY p_j = eps?!
#   TRY IT! If F_a is union-closed on {0..M-1} and has NO extra bits:
#     - Take F_a = {empty, {a}} union ... Wait: if you add {j} for j != a, then {j} union {k} = {j, k} -> generates 2^{M-1} sets, so p_j = 0.5!!
#     - You CANNOT add singletons! You must add a CHAIN: {j_1}, {j_1, j_2}, ..., {j_1..j_{M-1}}!
#     - Wait: on a chain of length M-1 plus {empty, {a}}, |F_a| = 2 + (M-1) = M+1, so p_{j_1} = (M-1)/(M+1) > 1/2 (HUGE, NEGATIVE D!!)!
#     - WHAT IF ALL SETS IN F_a CONTAIN {a} EXCEPT {empty}?!
#       No, {a} union {a, j_1} = {a, j_1}, STILL has p_{j_1} = (M-1)/(M+1) > 1/2!!
#     - Wait: to get p_j << 1/2 for ALL j != a, EVERY bit j != a must appear in VERY FEW sets of F_a!
#     - That means the union of those few sets CANNOT blow up, AND YET |F_a| MUST BE LARGE!!
#     - HOW CAN |F_a| BE LARGE IF ALL BITS j != a APPEAR IN VERY FEW SETS?!
#     - IT CAN'T!! Because if there are NO extra bits, the entropy H(F_a) <= sum_j h(p_j) <= h(p_a) + (M-1) h(eps)!!
#     - WAIT A SECOND!! TEST THAT RIGHT NOW!!

print("\n=== TEST: CAN A SINGLE UC FAMILY ON M BITS HAVE p_0 = 0.5 AND ALL OTHER p_j = eps? ===", flush=True)
# Wait: if |F_a| = 3: {empty, {a}, {a, j}} -> p_a = 2/3, p_j = 1/3, all other bits = 0!
# What if F_a = {empty, {a}, {a, 1}, {a, 1, 2}, ...}? No, bit 1 is in M-1 sets -> p_1 > 1/2!
# What if F_a = {empty, {0}, {0,1,2,...,M-1}} (just ONE extra set = all-1s!)?!
# CHECK THAT!!
# F_a = {empty, {a}, [M]}!!
# WAIT A SECOND!! CHECK IF F_a = {empty, {a}, [M]} IS UNION-CLOSED!!
#   empty | {a} = {a} in F_a!
#   empty | [M] = [M] in F_a!
#   {a} | [M] = [M] in F_a!
# YES!! F_a = {empty, {a}, [M]} IS 100% UNION-CLOSED!!
# NOW CHECK ITS MARGINALS:
#   - bit a: appears in 2 out of 3 sets -> p_a = 2/3 -> D(2/3) = -0.2222, h(2/3) = 0.9183!
#   - ALL OTHER M-1 bits j != a: appear in 1 out of 3 sets -> p_j = 1/3 -> D(1/3) = +0.2222, h(1/3) = 0.9183!!
# OH!! MY!! GOD!! COMPUTE THE RATIO FOR M FIBERS F_a = {empty, {a}, [M]}!!
#   - On fiber a (1 fiber): D(2/3) = -0.2222, h(2/3) = 0.9183!
#   - On fibers b != a (M - 1 fibers): D(1/3) = +0.2222, h(1/3) = 0.9183!
#   - TOTAL RATIO FOR EVERY BIT j in 0..M-1:
#       E[D(X_j | z)] / E[h(X_j | z)] = ((M - 2) * 0.2222) / (M * 0.9183) -> +0.2420 AS M -> INFTY!!
# WAIT A SECOND!! CHECK THAT!!
for M in [3, 4, 5, 6, 8, 10, 20]:
    # Build the FULL union-closed family F on 2M bits (prefix 0..M-1, target M..2M-1):
    # For each a in 0..M-1, put:
    #   (e_a, empty), (e_a, {a}), (e_a, [M])
    # For any prefix z with |z| >= 2, put ONLY (z, [M])!!
    # CHECK UNION CLOSURE OF F:
    #   - Two sets in same fiber e_a: union stays in F_a (UC!)
    #   - Set in e_a and set in e_b (a != b): prefix is e_a | e_b (weight 2), target is subset of [M] -> WAIT!!
    #     (e_a, empty) | (e_b, empty) = (e_a | e_b, empty)!! NOT (e_a | e_b, [M])!!
    #   OH!! HAHAHA!! YOU MUST ALSO INCLUDE (z, empty), (z, {a}), etc. for |z| >= 2 — WHICH MAKES THE UPPER FIBERS HUGE!!
    pass

# LET'S ACTUALLY TAKE THE UNION CLOSURE OF {(e_a, empty), (e_a, {a}), (e_a, [M])} FOR M = 3, 4, 5!
for M in [3, 4, 5]:
    gens = []
    all_t = ((1 << M) - 1) << M
    for a in range(M):
        ea = 1 << a
        gens.append(ea)                 # (e_a, empty)
        gens.append(ea | (1 << (M + a)))# (e_a, {a})
        gens.append(ea | all_t)         # (e_a, [M])
    F = closure(gens)
    pmask = (1 << M) - 1
    rem = list(range(M, 2 * M))
    rat, bj, eD, eH = check_step_ratio(F, pmask, rem)
    # Also check ALL subsets S of prefix!
    print(f"  M={M}: |F|={len(F):4d} | after prefix 0..M-1: min_j E[D]/E[h] = {rat:+.6f} (ED={eD:+.5f}, EH={eH:.5f})", flush=True)
