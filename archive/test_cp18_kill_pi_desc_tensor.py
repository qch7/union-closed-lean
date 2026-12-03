import math

def D(x):
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return x * (1.0 - x) * math.log2((1.0 - x) / x)

# EXACT DP / Analytic computation of D_{pi_desc}(G) for the 100% UNION-CLOSED family:
#   G = ({0} x F0^K)  U  ({1} x (Cube(a*K) x {1}^{b*K} x Cube(c_extra)))
# where F0 = (Cube(a) x 0^b) U ({1^a} x (Cube(b)\{0^b})), size m0 = 2^a + 2^b - 1.
# Notice:
#   - |F0^K| = m0^K.
#   - |F1| = 2^{a*K + c_extra}.
#   - For ANY x in F0^K (with C=0, S=0) and y in F1 (with B=1^{bK}, S=1):
#       x | y = (x_A | y_A, 1^{bK}, y_C, 1) in F1!
#   - Therefore G is 100% UNION-CLOSED for EVERY (a, b, K, c_extra)!!
#
# Let's FIRST verify on small K=2, a=2, b=2 by EXPLICIT ENUMERATION AND UC CHECK!
def uc_check(F):
    S = set(F)
    for x in F:
        for y in F:
            if (x | y) not in S:
                return False
    return True

def eval_D_explicit(F, n):
    m = len(F)
    H = math.log2(m)
    counts = [sum(1 for x in F if x & (1 << i)) for i in range(n)]
    perm = sorted(range(n), key=lambda i: (-counts[i], i))
    buckets = [F]
    tot = 0.0
    for bit in perm:
        mask = 1 << bit
        nb_list = []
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
    return tot / H, max(counts)/m, counts

# Explicit small test: a=2, b=2 (m0 = 7), K=2 (|F0^2|=49), c_extra=2 (|F1|=64) => n = 4 + 4 + 2 + 1 = 11, |G| = 113!
def build_explicit(a, b, K, c_extra):
    # F0 on (a+b) bits: 0..a-1 is A, a..a+b-1 is B
    fullA = (1 << a) - 1
    F0_single = list(range(1 << a)) + [fullA | (y << a) for y in range(1, 1 << b)]
    # Build F0^K: bits 0..aK-1 = A, aK..(a+b)K-1 = B, (a+b)K..(a+b)K+c-1 = C, last = S
    F0_K = [(0, 0)] # (A_bits, B_bits)
    for blk in range(K):
        nxt = []
        for ab, bb in F0_K:
            for elem in F0_single:
                ea = elem & fullA
                eb = elem >> a
                nxt.append((ab | (ea << (blk * a)), bb | (eb << (blk * b))))
        F0_K = nxt
    nA, nB = a * K, b * K
    F = [ab | (bb << nA) for ab, bb in F0_K]
    fullB_all = ((1 << nB) - 1) << nA
    bitS = 1 << (nA + nB + c_extra)
    for ab in range(1 << nA):
        for cb in range(1 << c_extra):
            F.append(ab | fullB_all | (cb << (nA + nB)) | bitS)
    return F, nA + nB + c_extra + 1

print("=== 1. EXPLICIT ENUMERATION + 100% UNION-CLOSED VERIFICATION ===")
for a, b, K, c_extra in [(2, 2, 2, 2), (2, 2, 3, 3), (3, 3, 2, 2), (2, 2, 4, 4)]:
    F, n = build_explicit(a, b, K, c_extra)
    if len(F) <= 1500:
        assert uc_check(F), "NOT UC!"
    ratio, pmax, counts = eval_D_explicit(F, n)
    m = len(F)
    print(f"  EXPLICIT (a={a}, b={b}, K={K}, c={c_extra}): n={n:2d}, |F|={m:5d}, pB={counts[a*K]/m:.4f}, pA={counts[0]/m:.4f}, pS={counts[-1]/m:.4f} | D_desc/H = {ratio:+.6f}")

# Now exact closed-form for arbitrary K (up to K=200)!
print("\n=== 2. EXACT CLOSED-FORM FOR ARBITRARY (a, b, K, c_extra) ===")
# Check exact formula against explicit K=3, a=2, b=2, c=3 first!
def exact_D_desc_tensor(a, b, K, c_extra):
    # Sizes:
    m0 = (1 << a) + (1 << b) - 1
    M0 = m0 ** K
    M1 = 1 << (a * K + c_extra)
    tot = M0 + M1
    # Marginals:
    # In F0_single: cA0 = 2^{a-1} + 2^b - 1, cB0 = 2^{b-1}
    cA0 = (1 << (a - 1)) + (1 << b) - 1
    cB0 = 1 << (b - 1)
    cB = M1 + (M0 // m0) * cB0
    cA = (M1 // 2) + (M0 // m0) * cA0
    cS = M1
    cC = M1 // 2
    if not (cB > cA and cB > cS and cB > cC):
        return None
    # B bits come FIRST! There are K blocks of b bits: B^{(1)}_1..B^{(1)}_b, ..., B^{(K)}_1..B^{(K)}_b.
    # For a single F0_single under B-then-A, let d0 = D_B(F0_single) (already known: D_A = 0 after B fixed!).
    d0 = 0.0
    for j in range(b):
        sz = (1 << a) + (1 << (b - j)) - 1
        d0 += (sz / m0) * D((1 << (b - j - 1)) / sz)
    # Wait: during B-splitting across blocks 0..K-1:
    # A bucket ONLY mixes F0^K and F1 if ALL previous B bits are 1!
    # The moment ANY B bit in block t (at bit j of block t) becomes 0, that 0-branch is PURELY inside F0^K!
    # Specifically, suppose we are in the unique ALL-1 prefix bucket before bit j of block t (0 <= t < K, 0 <= j < b):
    #   In F0^K, blocks 0..t-1 have all-1 B (each has ONLY 1 element: (1^a, 1^b)! Wait: CHECK!
    #   In F0_single = (Cube(a)x0^b) U (1^a x Cube(b)\{0^b}), how many elements have B_1=...=B_j = 1?
    #     For j=0: m0 = 2^a + 2^b - 1.
    #     For j>=1: 2^{b-j} (ALL of them have A = 1^a!!).
    #     For j=b (all-1 in block): 1 element (1^a, 1^b)!!
    #   So before bit j of block t, the ALL-1 prefix bucket has:
    #     F1 part: size M1 (all of F1 has B = 1^{bK}!)
    #     F0^K part:
    #       if j == 0: 1^t * m0 * m0^{K - 1 - t} = m0^{K - t}
    #       if j >= 1: 1^t * 2^{b-j} * m0^{K - 1 - t}
    D_tot = 0.0
    for t in range(K):
        rem_blocks = K - 1 - t
        m0_rem = m0 ** rem_blocks
        # Bit j = 0 of block t (split from all-1 prefix of size M1 + m0 * m0_rem):
        sz_all1 = M1 + m0 * m0_rem
        f0_b1 = (1 << (b - 1)) * m0_rem
        f0_b0 = (m0 - (1 << (b - 1))) * m0_rem # = (2^a + 2^{b-1} - 1) * m0_rem
        n1 = M1 + f0_b1
        D_tot += (sz_all1 / tot) * D(n1 / sz_all1)
        # Inside the 0-branch of (t, j=0) (PURE F0^K, size f0_b0):
        #   Block t has B_1 = 0, so remaining b-1 bits of block t have:
        #     d_rem_t = sum_{r=1}^{b-1} ((2^a + 2^{b-r} - 1) / (2^a + 2^{b-1} - 1)) * D(2^{b-r-1} / (2^a + 2^{b-r} - 1))
        #   AND each of the remaining `rem_blocks` untouched blocks contributes `d0`!!
        sz_t0 = (1 << a) + (1 << (b - 1)) - 1
        d_rem_t = 0.0
        for r in range(1, b):
            s_r = (1 << a) + (1 << (b - r)) - 1
            d_rem_t += (s_r / sz_t0) * D((1 << (b - r - 1)) / s_r)
        D_tot += (f0_b0 / tot) * (d_rem_t + rem_blocks * d0)
        # Now bits j = 1..b-1 of block t along the all-1 prefix:
        for j in range(1, b):
            sz_cur = M1 + (1 << (b - j)) * m0_rem
            f0_next1 = (1 << (b - j - 1)) * m0_rem
            f0_next0 = (1 << (b - j - 1)) * m0_rem
            D_tot += (sz_cur / tot) * D((M1 + f0_next1) / sz_cur)
            # Inside the 0-branch (PURE F0^K, size f0_next0):
            #   Block t already has B_1=1 and B_{j+1}=0, so remaining bits of block t are a pure Cube (D=0)!
            #   Each of the remaining `rem_blocks` untouched blocks contributes `d0`!
            D_tot += (f0_next0 / tot) * (rem_blocks * d0)
    # Finally, after ALL bK bits of B are 1: bucket has M1 elements of F1 + 1 element (1^{aK}, 1^{bK}, 0^c, 0) of F0^K!
    # Wait: that 1 extra element gives tiny negative D ~ O(1/M1) when splitting A, S, C. Let's include its EXACT bound (<= 0, negligible, let's compute it exactly too!).
    # Wait: after B = 1^{bK}, remaining order is A (or S) -> C.
    # For each bit of A (aK bits), all-1 prefix has size 2^{aK - i + c} + 1 -> D = -O(1/M1). Let's add exact sum!
    # Check relative order of S, A, C:
    # Inside B=1^{bK}, size = M1 + 1. On F1, A and C are pure cubes and S=1. On the 1 element of F0^K, A=1^{aK}, C=0^c, S=0!
    # If S comes before A: S splits (M1, 1) -> D(M1/(M1+1)), then both branches are pure cubes!
    # If A comes before S: aK steps of (2^{rem}+1), then S splits (2^c, 1)!
    if cS >= cA:
        D_tot += ((M1 + 1) / tot) * D(M1 / (M1 + 1))
    else:
        for i in range(a * K):
            sz = (1 << (a * K - i + c_extra)) + 1
            D_tot += (sz / tot) * D(((1 << (a * K - i - 1 + c_extra)) + 1) / sz)
        sz_s = (1 << c_extra) + 1
        D_tot += (sz_s / tot) * D((1 << c_extra) / sz_s)
    H = math.log2(tot)
    return D_tot / H, cB/tot, cA/tot, cS/tot

print("  Cross-check exact formula vs explicit (a=2,b=2,K=3,c=3):", exact_D_desc_tensor(2, 2, 3, 3))
print("  Cross-check exact formula vs explicit (a=2,b=2,K=4,c=4):", exact_D_desc_tensor(2, 2, 4, 4))

for a, b in [(2, 2), (3, 3), (4, 4), (5, 5), (2, 3), (3, 4)]:
    best_r = (-1e9, None)
    for K in [2, 3, 4, 5, 8, 12, 20, 40, 80, 150]:
        # Choose c_extra so M1 = 2^{aK + c_extra} is JUST above M0 = m0^K!
        m0 = (1 << a) + (1 << b) - 1
        c_min = int(math.ceil(K * (math.log2(m0) - a)))
        for dc in [-1, 0, 1, 2]:
            ce = c_min + dc
            if ce < 0: continue
            res = exact_D_desc_tensor(a, b, K, ce)
            if res is not None and res[0] > best_r[0]:
                best_r = (res[0], (K, ce, res[1], res[2], res[3]))
    print(f"  TENSOR (a={a}, b={b}): MAX D_desc/H = {best_r[0]:+.6f} at {best_r[1]}")
