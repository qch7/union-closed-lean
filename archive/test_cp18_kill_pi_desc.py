import math

def D_func(x):
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return x * (1.0 - x) * math.log2((1.0 - x) / x)

def eval_D_perm(F, perm):
    m = len(F)
    if m <= 1:
        return 0.0, 0.0
    H = math.log2(m)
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

def uc_check(F):
    S = set(F)
    for x in F:
        for y in F:
            if (x | y) not in S:
                return False
    return True

# Family: bits 0..a-1 = A, bits a..a+b-1 = B, bit a+b = C (extra bit for F1).
# Wait: EVEN CLEANER! No control bit needed between F0 and F1 if F0 has B != 1^b and F1 has B = 1^b!
# Specifically:
#   F0 = (Cube(a) x {0}^b x {0}) U ({1}^a x Cube(b) x {0})
#   F1 = (Cube(a) x {1}^b x {0}) U (U_r x {1}^b x {1})  where U_r is ANY upset of Cube(a) of size r!
# Check union-closedness!
#   Any element of F0 has C=0.
#   Any element of F1 has B=1^b.
#   (x, 0^b, 0) | (y, 1^b, c) = (x|y, 1^b, c): if c=0 it's in Cube(a)x{1^b}x{0}; if c=1 then y in U_r => x|y in U_r (upset!) => in F1!
#   (1^a, z, 0) | (y, 1^b, c) = (1^a, 1^b, c): since 1^a in U_r (for r>=1), it's in F1!
#   100% UNION-CLOSED FOR EVERY a, b, and EVERY upset U_r of Cube(a)!!
# Wait: what if we take MULTIPLE extra bits C_1, ..., C_k (or an upset with low A-weight — no, upset has high A-weight, wait:
#   if C=1 only on {1^a}x{1^b}, r=1 adds +1 to B and +1 to A.
#   Wait: to make count(B) > count(A), we want elements in F1 with B=1^b and A having LOW weight (<= 0.5)!
#   EASY!! Put C = 1 on (Cube(a) x {1}^b x {1})! Every element in Cube(a) has average A-weight 0.5, while B-weight is 1.0!!
#   And on F0, instead of Cube(a), put (Cube(a) x {0}^b x {0}) U ({1}^a x (Cube(b)\{1^b}) x {0}).
#   Let's also allow k control bits on F1: F1 = Cube(a) x {1}^b x G_C, where G_C is ANY UC family of size M containing 0^k!
#   Then for ANY M >= 1:
#     |F| = (2^a + 2^b - 2) + M * 2^a  (since (1^a, 1^b, 0) is in F1 when 0 in G_C!)
#     count(A_i) = 2^{a-1} + (2^b - 2) + M * 2^{a-1} = (M+1)*2^{a-1} + 2^b - 2
#     count(B_j) = 0 + (2^{b-1} - 1) + M * 2^a       = M*2^a + 2^{b-1} - 1
#   COMPARE count(B_j) vs count(A_i)!!
#     count(B_j) - count(A_i) = (M - 1)*2^{a-1} - (2^{b-1} - 1)!!
#   WHOA!! PICK M = 2 (just ONE bit C in {0, 1}, so G_C = {0, 1}!) AND b <= a!!
#   Wait: if M = 2, then count(B_j) - count(A_i) = 2^{a-1} - 2^{b-1} + 1 > 0 ALWAYS when b <= a!!
#   AND WHAT IS p_B WHEN M = 2 AND b << a?!
#     |F| = 3 * 2^a + 2^b - 2!
#     p_B = (2 * 2^a + 2^{b-1} - 1) / (3 * 2^a + 2^b - 2) ~ 2/3! (Too high, ~0.667!)
#   AHA! To get p_B JUST ABOVE 0.5, we want M = 1 + eps (e.g. G_C = a UC family on k bits with size 2^k + 1? No, we want M slightly > 1, so we can make F0 have size ~ M * 2^a by taking F0's bottom to be M_0 * 2^a? No, if F0's bottom is Cube(a) x G_0 x {0}^b, wait: then F1 needs G_0 | G_C <= G_C!)
#   EVEN BETTER!! Make G_C = {0, 1}^k \ {0^k}? No, need 0^k in G_C so F0 | F1 <= F1.
#   How to get fractional M = 1 + r / 2^a? Use k extra bits that ONLY turn on with Cube(a):
#   Wait: in F0 = (Cube(a) x {0}^b) U ({1}^a x Cube(b)), just replace {0}^b with {0}^b, and let F1 = Cube(a) x {1}^b x {0} U (Cube(a-1) x {1} x {1}^b x {1})?
#   YES!! That gives M = 1.5, 1.25, 1.125, ... (ANY dyadic rational M = 1 + 2^{-t}!!)
#   CHECK M = 1 + 2^{-t}:
#     Let bit a+b be C, and when C=1 we fix the first t bits of A to 1, and let the rest of A be free!
#     Wait: that adds 1s to the first t bits of A, NOT to the remaining a-t bits of A!
#     For the remaining a-t bits of A, their count only grows by 0.5 * 2^{a-t}, while B grows by 1.0 * 2^{a-t}!!
#     Let's test BOTH fractional M AND direct ratio sweep!

best = (-1e9, None)
for a in [4, 5, 6, 7]:
    for b in [3, 4, 5, 6, 7]:
        if a + b > 12: continue
        fullA = (1 << a) - 1
        fullB = ((1 << b) - 1) << a
        # Test M = 1 + s/2^t by adding s=1..3 upsets or subcubes on extra bits!
        # Simplest: F0 = Cube(a) x 0^b U 1^a x (Cube(b)\{1^b})
        # F1 = (Cube(a) x 1^b) on C=0, PLUS (fix 0..t-1 of A to 1, rest of A free, B=1^b, C=1)
        F0 = list(range(1 << a)) + [fullA | (y << a) for y in range(1, (1 << b) - 1)]
        F1_base = [x | fullB for x in range(1 << a)]
        for t in range(0, a + 1):
            # Upset: elements of Cube(a) that have bits 0..t-1 all 1
            mask_t = (1 << t) - 1
            F1_ext = [(x | fullB | (1 << (a + b))) for x in range(1 << a) if (x & mask_t) == mask_t]
            F = F0 + F1_base + F1_ext
            n = a + b + 1
            if a <= 4 and b <= 4 and t <= 2:
                assert uc_check(F), f"Not UC for a={a},b={b},t={t}"
            m = len(F)
            counts = [sum(1 for x in F if x & (1 << i)) for i in range(n)]
            perm = sorted(range(n), key=lambda i: (-counts[i], i))
            d, H = eval_D_perm(F, perm)
            ratio = d / H
            if ratio > best[0]:
                best = (ratio, (a, b, t, m, [c/m for c in counts[:a]], counts[a]/m, counts[a+b]/m))
            if ratio > 0:
                print(f"!!! POSITIVE D_desc/H = {ratio:+.6f} at a={a}, b={b}, t={t}, |F|={m}, p_B={counts[a]/m:.4f}, p_A_min={min(counts[:a])/m:.4f}, p_A_max={max(counts[:a])/m:.4f}")

print("Best from Fractional-M Flip:", best)

# WAIT A SECOND! What if in F0 we have NO Cube(a) at all on the bottom, just a HUGE low-marginal UC family,
# or we make B appear BEFORE A by making A have marginal < 0.5?!
# WAIT!! How can a UC family F have ALL bits of A with marginal < 0.5, ALL bits of B with marginal ~ 0.501,
# AND splitting on B first gives HUGE positive D?!
# CHECK: In F = F0 U F1 above, count(A) had a+b bits where B=0 on Cube(a)x0^b!
# Why did p_B = (1 + 2^{-t}) / (2 + 2^{-t}) STILL stay > 0.5?
# Wait: for t=3, (1 + 0.125)/(2 + 0.125) = 1.125 / 2.125 = 0.5294!!
# WHY DIDN'T THAT GIVE POSITIVE D_desc?! Let's print the details for a=6, b=5, t=3!
a, b, t = 6, 5, 3
fullA = (1 << a) - 1
fullB = ((1 << b) - 1) << a
F0 = list(range(1 << a)) + [fullA | (y << a) for y in range(1, (1 << b) - 1)]
F1_base = [x | fullB for x in range(1 << a)]
mask_t = (1 << t) - 1
F1_ext = [(x | fullB | (1 << (a + b))) for x in range(1 << a) if (x & mask_t) == mask_t]
F = F0 + F1_base + F1_ext
n = a + b + 1
m = len(F)
counts = [sum(1 for x in F if x & (1 << i)) for i in range(n)]
perm = sorted(range(n), key=lambda i: (-counts[i], i))
d, H = eval_D_perm(F, perm)
print(f"\nInspect a={a}, b={b}, t={t}: |F|={m}, D_desc/H={d/H:+.6f}")
print("  counts/m:", [(i, round(counts[i]/m, 4)) for i in perm])
# Print step-by-step D contributions along perm!
buckets = [F]
for idx, bit in enumerate(perm):
    mask = 1 << bit
    next_b = []
    d_step = 0.0
    for B in buckets:
        nb = len(B)
        if nb <= 1: continue
        b1 = [x for x in B if x & mask]
        n1 = len(b1)
        if 0 < n1 < nb:
            d_step += (nb / m) * D_func(n1 / nb)
            b0 = [x for x in B if not (x & mask)]
            if len(b0) > 1: next_b.append(b0)
            if n1 > 1: next_b.append(b1)
        else:
            next_b.append(B)
    buckets = next_b
    print(f"  step {idx:2d} (bit {bit:2d}, p={counts[bit]/m:.4f}): d_step = {d_step:+.6f}")
