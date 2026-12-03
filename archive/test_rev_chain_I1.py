import math, numpy as np
from stress_test_hard_families import eval_family_exact, uc_closure

print("=== Testing Reversed-Chain Attack on (I1), (H1), (H0) ===")

# Construction 1: A = chain on {1..k}: {k}, {k-1,k}, ..., {1..k} plus empty set.
# Plus element 0 (the switch): B = {S subseteq {1..k} : ...} where 1 is in ALL of B, and B is closed under union with A!
# Specifically, take gens = chain A + {0, 1} + some sets containing 0 and {1,2,...}
for k in [5, 6, 7, 8, 9, 10, 12]:
    n = k + 1
    # element 0 is switch; elements 1..k form the chain
    # A: empty, {k}, {k-1,k}, ..., {1..k}
    A = [0]
    cur = 0
    for i in range(k, 0, -1):
        cur |= (1 << i)
        A.append(cur)
    # Now build B: take reverse prefixes {1}, {1,2}, ..., {1..k-1} plus all their unions with A!
    # Wait: every B_j = {1..j} U {r..k} for 1 <= j < r <= k+1! That has size ~ k^2/2!
    # Too big? No, let's check both!
    B_gens = []
    cur = 0
    for i in range(1, k+1):
        cur |= (1 << i)
        B_gens.append(cur)
    # Close B under union with A and itself
    B_set = set(B_gens)
    changed = True
    while changed:
        changed = False
        new_b = set()
        for b in B_set:
            for a in A:
                u = b | a
                if u not in B_set:
                    new_b.add(u)
            for b2 in B_set:
                u = b | b2
                if u not in B_set:
                    new_b.add(u)
        if new_b:
            B_set |= new_b
            changed = True
    fam = A + [(1 << 0) | b for b in B_set]
    res = eval_family_exact(fam, n)
    print(f"  RevChain-1 k={k} (m={res['m']}, |A|={len(A)}, |B|={len(B_set)}): H1={res['H1']:.6f}, H0={res['H0']:.6f}, I1_min={res['I1_min']:.6f}, pr={res['min_proj_reimer']:.6f}")

# Construction 2: Make |A| HUGE compared to |B|? No, |B| must be >= |A|?
# Wait: does |B| have to be >= |A|?!
# NO! If B = { {1..k} } (size 1!), then A U ({0} + B) IS union-closed!
# Wait: if B has only {1..k}, p_0 = 1/(|A|+1) is tiny!
# What if we add r copies of {0, ...} (i.e. a Boolean cube on extra elements E = {k+1..k+r}) attached to {1}?!
# WAIT A SECOND!
# Suppose E = {k+1..k+r}, and B_all = { {1} U S U A_elem : S subseteq E, A_elem in A }!
# No, wait: if {1} U S is in F, then its union with A_elem is {1} U S U A_elem!
# Let's make A = chain on {1..k} PLUS a huge cube on something?
# Even simpler: we want:
# 1) A is a chain on {1..k}, so in A: p_k > p_{k-1} > ... > p_1.
# 2) We want OVERALL p_1 > p_2 > ... > p_k, while A STILL has significant weight (say 1/2)!
# Wait: in F = A U ({0} + B), for A to have weight ~1/2, we need |B| ~ |A|!
# For p_1(F) > p_k(F) when |B| ~ |A|:
# In A, sum of 1s is 1, sum of k is k.
# So in B, we need #(1 in B) - #(k in B) > k - 1!
# Since |B| >= |A| = k+1? Wait: can |B| = k+1 with #(1 in B) = k+1 and #(k in B) = 1?!
# NO! Because {k} in A, so for every b in B, b U {k} MUST be in B!
# Thus in B, #(k in B) >= |B|/2 ALWAYS!!
# AHA!! So #(1 in B) - #(k in B) <= |B|/2!
# To beat k - 1, we need |B|/2 > k - 1, i.e., |B| > 2k - 2, i.e. |B| >= 2|A|!
# Let's test B = { {1} U S : ... } with |B| ~ 2|A| .. 5|A|, AND ALSO test when A is a CHAIN of CUBES or a chain with small k and B is a reverse chain of cubes!

print("\n=== Testing Construction 2: Chain A with reversed-marginal B (varying |B|/|A|) ===")
# Take A = chain on {1..k} (size k+1), plus we replicate A?
# Better: A = chain on {1..k} x 2^{E} where E is disjoint!
# Wait: if A = chain(1..k) x 2^E, then |A| = (k+1)*2^e.
# What if B = {1..j} x ...? Still {k} in A forces p_k(B) >= 1/2!
# Wait: what if instead of {k} in A, A's chain has blocks of size 1, and B has |B| = 3|A| so p_1 > p_2 > ... > p_k!
# Let's test k=4..12 with B = closure of { {1..j} U ... } AND ALSO adding extra elements in B!
for k in [5, 8, 10, 12]:
    # A = chain on 0..k-1: 0, {k-1}, {k-2,k-1}, ..., {0..k-1}
    A = [0]
    cur = 0
    for i in range(k-1, -1, -1):
        cur |= (1 << i)
        A.append(cur)
    # Build B containing {0..j} for j=0..k-1, closed under union with A.
    # Actually, let's build F directly by taking switch elements s_1..s_r so |B| can be tuned!
    for r in [1, 2, 3]:
        n = k + r
        # B0 = { {0, 1, ..., j} | a : ... } wait: if B0 = { {0..j} U a }, let's check p_0..p_{k-1}
        # Even simpler: B0 = { {0..k-2} U {k-1}? } No, we want p_0 > p_1 > ... > p_{k-1}!
        # Take B0 = { {0..j} U a : j in 0..k-1, a in A } -> each pair (j, t) with t=0..k gives {0..j} U {k-t..k-1}
        B0 = set()
        for j in range(k):
            pref = (1 << (j+1)) - 1
            for a in A:
                B0.add(pref | a)
        # Replicate B0 across all nonempty subsets of the r switch bits {k..k+r-1}!
        fam = list(A)
        for smask in range(1, 1 << r):
            shift = smask << k
            for b in B0:
                fam.append(shift | b)
        res = eval_family_exact(fam, n)
        # Also print marginals of 0..k-1
        p = [sum((x >> i) & 1 for x in fam) / len(fam) for i in range(k)]
        print(f"  k={k}, r={r} (m={res['m']}): p[0]={p[0]:.3f}, p[k-1]={p[-1]:.3f}, H1={res['H1']:.6f}, I1_min={res['I1_min']:.6f}")
