import math, numpy as np

def h_s(x):
    if x <= 1e-15 or x >= 1-1e-15: return 0.0
    return -x*math.log2(x) - (1-x)*math.log2(1-x)

# 1. Exact check of F_k(a): F = ({0^k} x {0,1}^m) u (chain {0^{k-1}1, ..., 1^k} x {1^m})
#    Let prob of 0^k x {0,1}^m be 1-lam, and prob of each of k chain elements be lam/k!
#    Wait: for uniformity, 2^m / k = (1-lam)/lam => m = log2(k * (1-lam)/lam)!
print("=== 1. F_chain_block: ({0^k} x {0,1}^m) u (chain_k x {1^m}) ===")
best_r = 1.0; best_c = None
for k in [2, 5, 10, 20, 50, 200]:
    for m in range(0, 20):
        tot = (1 << m) + k
        # Order: chain bits 1..k first, then {0,1}^m bits k+1..k+m!
        # Chain bit j (1..k): has 1 on top j chain elements -> p_j = j / tot!
        # Conditional entropy of chain bit j: given 0^{j-1}, the remaining elements are:
        #   2^m elements of 0^k x {0,1}^m, plus (k - j + 1) chain elements!
        #   Wait: among those (2^m + k - j + 1) elements, ONLY 1 element has bit j = 1 (the one with 0^{j-1} 1 1^{k-j} 1^m)!!
        #   WAIT: check! Chain elements are 0^{k-1}1, 0^{k-2}11, ..., 1^k!
        #   Bit 1 is 1 ONLY on 1^k (1 element out of 2^m + k)!
        #   Given bit 1 = 0, bit 2 is 1 ONLY on 01^{k-1} (1 element out of 2^m + k - 1)!
        #   ... Given 0^{j-1}, bit j is 1 ONLY on 0^{j-1}1^{k-j+1} (1 element out of 2^m + k - j + 1)!
        num = 0.0; den = 0.0
        for j in range(1, k + 1):
            rem = (1 << m) + k - j + 1
            pj = j / tot
            Hj = (rem / tot) * h_s(1.0 / rem)
            num += pj * Hj; den += Hj
        # Last m bits: given 0^k (prob 2^m / tot), they are Unif({0,1}^m) -> H_i = 2^m / tot!
        # Marginal of each of last m bits: p_i = (2^{m-1} + k) / tot!
        if m > 0:
            ps = ((1 << (m - 1)) + k) / tot
            Hs = m * ((1 << m) / tot)
            num += ps * Hs; den += Hs
        r = num / den
        if r < best_r:
            best_r = r; best_c = (k, m, tot)
print(f"  MIN ratio = {best_r:.6f} at k={best_c[0]}, m={best_c[1]}, |F|={best_c[2]}")

# 2. WHAT ABOUT REPEATEDLY APPLYING THE SAME OPERATION:
#    Wait: why did the chain of length n+1 give 0.4427?
#    What about a GENERAL POSET U(P) (e.g. a rooted tree, or k chains joined at top, or k chains joined at bottom)?!
#    Let's test: K independent chains of length L, PLUS top/bottom, AND K-regular trees, AND random UC families on n=6, 7, 8!
def eval_ratio_list(elems, n):
    # elems: list of ints in 0..2^n-1 (unique)
    M = len(elems)
    arr = np.array(elems, dtype=np.int64)
    # p_k for bit k (MSB = 0 .. LSB = n-1)
    bits = np.stack([((arr >> (n - 1 - k)) & 1) for k in range(n)], axis=1) # (M, n)
    p = bits.mean(axis=0)
    # Compute H(X_k | X_{<k}) by grouping prefixes!
    num = 0.0; den = 0.0
    for k in range(n):
        if k == 0:
            q = p[0]
            Hk = h_s(float(q))
        else:
            # group by prefix arr >> (n - k)
            pref = arr >> (n - k)
            # count total and count with bit k == 1
            order = np.argsort(pref)
            pref_s = pref[order]
            b_s = bits[order, k]
            changes = np.concatenate([[0], np.where(pref_s[1:] != pref_s[:-1])[0] + 1, [M]])
            Hk = 0.0
            for a, b in zip(changes[:-1], changes[1:]):
                cnt = b - a
                if cnt <= 1: continue
                ones = int(b_s[a:b].sum())
                if 0 < ones < cnt:
                    Hk += (cnt / M) * h_s(ones / cnt)
        num += p[k] * Hk; den += Hk
    return num / den, p

print("\n=== 2. Searching random & structured UC families on n=6, 8, 10, 12 ===")
rng = np.random.default_rng(42)
for n in [6, 8, 10]:
    best_r = 1.0; best_info = None
    for trial in range(400):
        # Generate random UC family by union-closing k random sets (biased toward chains/sparse/low-weight!)
        if trial < 150:
            k = rng.integers(2, 8)
            gens = [int(rng.integers(1, 1 << n)) for _ in range(k)]
        elif trial < 300:
            # sparse generators (weight 1 or 2 or nested!)
            k = rng.integers(3, 10)
            gens = []
            for _ in range(k):
                w = rng.integers(1, max(2, n//2))
                pos = rng.choice(n, size=w, replace=False)
                g = sum(1 << int(x) for x in pos)
                gens.append(g)
        else:
            # chain + perturbations!
            gens = [((1 << j) - 1) for j in range(1, n + 1)]
            # drop some or flip a bit
            for _ in range(rng.integers(1, 4)):
                gens.append(int(rng.integers(1, 1 << n)))
        F = {0}
        for g in gens:
            F = F | {x | g for x in F} | {g}
            if len(F) > 120: break
        if len(F) < 2: continue
        elems = sorted(F)
        # Try BOTH natural order AND sorted-by-p ascending order (worst order for Hcond!)
        r, p = eval_ratio_list(elems, n)
        if r < best_r: best_r = r; best_info = (len(elems), p)
        # Reorder coordinates in ascending order of p!
        ord_p = np.argsort(p)
        # remap bits
        elems_re = []
        for x in elems:
            y = 0
            for new_k, old_k in enumerate(ord_p):
                if (x >> (n - 1 - int(old_k))) & 1:
                    y |= (1 << (n - 1 - new_k))
            elems_re.append(y)
        r2, p2 = eval_ratio_list(elems_re, n)
        if r2 < best_r: best_r = r2; best_info = (len(elems), p2)
    print(f"  n={n:2d}: MIN sum(p_i H_i)/H = {best_r:.6f} (|F|={best_info[0]}, p={np.round(best_info[1], 3)})")

# 3. WAIT A SECOND!! TEST THE *CHAIN OF DIAMONDS / HYPERCUBES* AND *GENERAL ORDER OF CHAIN*!!
#    In a chain of length N+1: 00..0, 00..1, ..., 11..1 (in ascending p order), we got 0.4427 at n=10!
#    Check n = 2..40 exact for chain:
print("\n=== 3. Exact chain of length n+1 (ascending p order) ===")
min_ch = 1.0; min_n = 0
for n in range(1, 41):
    num = 0.0; den = 0.0
    for k in range(1, n + 1):
        pk = k / (n + 1)
        Hk = ((n + 2 - k) / (n + 1)) * h_s(1.0 / (n + 2 - k))
        num += pk * Hk; den += Hk
    r = num / den
    if r < min_ch: min_ch = r; min_n = n
print(f"  Chain min over n=1..40: {min_ch:.6f} at n={min_n}")

# 4. WAIT A SECOND!! WHAT ABOUT A *NON-UNIFORM* CHAIN (e.g. exponential weights or power-law weights on a chain, STILL INCREASING, so V1(mu) = H(mu)!!)?!
#    STOP EVERYTHING!! CHECK AN INCREASING DISTRIBUTION ON A CHAIN {0^n, 0^{n-1}1, ..., 1^n}!!
#    By Theorem 9, EVERY increasing distribution on a chain satisfies V1(mu) = H(mu)!!
#    Wait: DOES an increasing distribution on a chain satisfy (Padded-L1-como)?!
#    YES!! Because along a chain, X <= Y always => mu(X) <= mu(Y), so (log2(mu(X)/mu(Y)))_+ = 0 IDENTICALLY!!
#    CHECK THE RATIO sum(p_i H_i) / H FOR AN INCREASING DISTRIBUTION ON A CHAIN RIGHT NOW!!
print("\n=== 4. INCREASING (non-uniform) distribution on a chain (satisfies V1=H AND Padded-L1-como!!) ===")
best_ch_nu = 1.0; best_cfg = None
for n in [5, 10, 20, 50]:
    for alpha in [0.0, 0.2, 0.5, 1.0, 2.0, 5.0]:
        # w_j proportional to (j + 1)^alpha (increasing!) or exp(alpha * j / n)
        for mode in ['pow', 'exp']:
            if mode == 'pow': w = np.array([(j + 1)**alpha for j in range(n + 1)], dtype=float)
            else: w = np.array([math.exp(alpha * j / n) for j in range(n + 1)], dtype=float)
            w /= w.sum()
            # element j has 0^{n-j} 1^j.
            # Bit k (1..n): 1 on elements j >= n - k + 1? Wait: bit 1 is MSB, 1 ONLY on j = n!
            # So bit k is 1 on j >= n - k + 1 -> p_k = sum_{j >= n-k+1} w[j]!
            # Given 0^{k-1} (which is j <= n - k + 1, prob S_k = sum_{j=0}^{n-k+1} w[j]):
            #   bit k = 1 iff j == n - k + 1 (prob w[n-k+1] / S_k)!
            num = 0.0; den = 0.0
            for k in range(1, n + 1):
                idx_j = n - k + 1
                pk = float(w[idx_j:].sum())
                Sk = float(w[:idx_j + 1].sum())
                Hk = Sk * h_s(float(w[idx_j] / Sk))
                num += pk * Hk; den += Hk
            r = num / den
            if r < best_ch_nu:
                best_ch_nu = r; best_cfg = (n, mode, alpha)
print(f"  Increasing chain min ratio = {best_ch_nu:.6f} at {best_cfg}")
