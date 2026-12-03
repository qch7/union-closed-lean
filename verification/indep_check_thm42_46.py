"""Independent brute-force sanity checks (written fresh, shares no code with the CP19 scripts).

A) Theorem 42:  sum_j p_{s_j} H(Y_{s_j} | Y_{s_<j}) >= c42 * H(Y)   for uniform Y on a union-closed F, any order s.
B) Theorem 46:  purely entropic statement about greedy universe T (submodularity only).
"""
import itertools, math, random, sys
import numpy as np

C42 = 0.382885259


def H(probs):
    p = np.array([x for x in probs if x > 0], dtype=float)
    return float(-(p * np.log2(p)).sum())


def closure(gens, n):
    fam = {0}
    for g in gens:
        fam |= {s | g for s in fam}
        fam.add(g)
    return fam


def joint_entropy_table(fam, n):
    """H(A_S) for every subset S (bitmask) under the uniform distribution on fam."""
    fam = list(fam)
    N = len(fam)
    tab = {}
    for S in range(1 << n):
        cnt = {}
        for x in fam:
            cnt[x & S] = cnt.get(x & S, 0) + 1
        tab[S] = H([c / N for c in cnt.values()])
    return tab


def test_thm42(trials, n, rng):
    worst = (9, None)
    for _ in range(trials):
        k = rng.randint(1, 5)
        gens = [rng.getrandbits(n) for _ in range(k)]
        fam = closure(gens, n)
        if len(fam) < 2:
            continue
        N = len(fam)
        tab = joint_entropy_table(fam, n)
        Hy = tab[(1 << n) - 1]
        if Hy < 1e-9:
            continue
        p = [sum((x >> i) & 1 for x in fam) / N for i in range(n)]
        for _ in range(6):
            order = list(range(n))
            rng.shuffle(order)
            pref, tot = 0, 0.0
            for j in order:
                tot += p[j] * (tab[pref | (1 << j)] - tab[pref])
                pref |= 1 << j
            r = tot / Hy
            if r < worst[0]:
                worst = (r, (sorted(fam), order, p))
    return worst


def test_thm46(trials, n, rng, delta):
    """Random joint distribution of n bits (sparse support) -> greedy T -> check inequality for all (m,k)."""
    bad, checked = [], 0
    for _ in range(trials):
        supp = rng.randint(2, 1 << n)
        pts = rng.sample(range(1 << n), min(supp, 1 << n))
        w = np.array([rng.random() ** rng.choice([1, 3]) for _ in pts])
        w /= w.sum()
        tab = {}
        for S in range(1 << n):
            cnt = {}
            for x, wi in zip(pts, w):
                cnt[x & S] = cnt.get(x & S, 0) + wi
            tab[S] = H(cnt.values())
        # greedy
        T, S = [], 0
        while True:
            best, bj = -1, None
            for j in range(n):
                if not (S >> j) & 1:
                    g = tab[S | (1 << j)] - tab[S]
                    if g > best:
                        best, bj = g, j
            if bj is None or best <= delta:
                break
            T.append(bj)
            S |= 1 << bj
        N = len(T)
        if N < 2:
            continue
        # h_k = E_perm H(A_{pi(k+1)} | A_{pi(<=k)})
        hk = []
        for k in range(N):
            vals = []
            for sub in itertools.combinations(T, k):
                m_ = sum(1 << j for j in sub)
                for j in T:
                    if j not in sub:
                        vals.append(tab[m_ | (1 << j)] - tab[m_])
            hk.append(sum(vals) / len(vals))
        hbar = tab[S] / N
        for m in range(1, N):
            for k in range(1, N):
                rhs = (1 - (1 - k / N) ** (N / m)) * sum(hk[:m]) / N + (1 - k / N) * delta
                checked += 1
                if hbar < rhs - 1e-12:
                    bad.append((N, m, k, hbar, rhs, hk))
    return checked, bad


if __name__ == "__main__":
    rng = random.Random(1)
    for n in (4, 5, 6, 7):
        r, info = test_thm42(3000, n, rng)
        print(f"[Thm42] n={n}: min ratio sum p_j H_j / H = {r:.6f}  (claimed >= {C42})")
    for delta in (0.05, 0.1, 0.3):
        for n in (4, 5, 6):
            checked, bad = test_thm46(1500, n, rng, delta)
            print(f"[Thm46] delta={delta} n={n}: checked {checked} (m,k) pairs, violations = {len(bad)}")
            if bad:
                N, m, k, hbar, rhs, hk = bad[0]
                print("   example: N=%d m=%d k=%d hbar=%.5f rhs=%.5f h_k=%s" % (N, m, k, hbar, rhs, np.round(hk, 4)))
