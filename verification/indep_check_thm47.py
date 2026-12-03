"""Test Theorem 47 and h-monotonicity on REAL union-closed families (uniform measure).

Thm 47 (as stated in the progress summary), for T = greedy universe (threshold delta), N=|T|>=1,
B = H(A_Tbar | A_T)/N, and every k in 0..N-1:
   q_k >= (c42 - t0)/(N-k) * sum_{j=k}^{N-1} h_j  -  (1-c42) * N/(N-k) * B
with
   h_k = E_{S uniform k-subset of T, j uniform in T\\S} H(A_j | A_S)
   q_k = E_{S, j} E_{a ~ A_S} [ (x_a - t0)_+ * hbin(x_a) ],  x_a = P(A_j = 1 | A_S = a)

Also tested: h_k nonincreasing in k (the 'mono' constraint of the LP).
"""
import itertools, random, sys
import numpy as np

C42 = 0.382885259
T0 = 0.332


def hb(x):
    if x <= 0 or x >= 1:
        return 0.0
    return -(x * np.log2(x) + (1 - x) * np.log2(1 - x))


def closure(gens):
    fam = {0}
    for g in gens:
        fam |= {s | g for s in fam}
        fam.add(g)
    return fam


def analyse(fam, n, delta, tsel="greedy", rng=None):
    fam = sorted(fam)
    M = len(fam)
    arr = np.array(fam)
    tab = np.zeros(1 << n)
    for S in range(1 << n):
        _, c = np.unique(arr & S, return_counts=True)
        p = c / M
        tab[S] = -(p * np.log2(p)).sum()
    full = (1 << n) - 1
    if tsel == "greedy":
        T, S = [], 0
        while True:
            best, bj = -1.0, None
            for j in range(n):
                if not (S >> j) & 1:
                    g = tab[S | (1 << j)] - tab[S]
                    if g > best:
                        best, bj = g, j
            if bj is None or best <= delta:
                break
            T.append(bj); S |= 1 << bj
    else:  # arbitrary subset
        T = [j for j in range(n) if rng.random() < 0.6]
        S = sum(1 << j for j in T)
    N = len(T)
    if N < 1:
        return None
    B = (tab[full] - tab[S]) / N
    h = np.zeros(N); q = np.zeros(N)
    for k in range(N):
        hv, qv, cnt = 0.0, 0.0, 0
        for sub in itertools.combinations(T, k):
            m_ = sum(1 << j for j in sub)
            keys = arr & m_
            for j in T:
                if j in sub:
                    continue
                cnt += 1
                hv += tab[m_ | (1 << j)] - tab[m_]
                # q: group by prefix value
                bits = (arr >> j) & 1
                d = {}
                for key, b in zip(keys, bits):
                    t = d.setdefault(int(key), [0, 0]); t[0] += 1; t[1] += int(b)
                for tot, ones in d.values():
                    x = ones / tot
                    qv += (tot / M) * max(x - T0, 0.0) * hb(x)
        h[k] = hv / cnt; q[k] = qv / cnt
    slack47 = []
    for k in range(N):
        rhs = (C42 - T0) / (N - k) * h[k:].sum() - (1 - C42) * N / (N - k) * B
        slack47.append(q[k] - rhs)
    mono = np.min(h[:-1] - h[1:]) if N > 1 else 0.0
    return N, B, h, q, np.array(slack47), mono


def rand_family(n, rng):
    dens = rng.choice([0.15, 0.25, 0.4, 0.5, 0.65])
    k = rng.randint(1, 6)
    gens = []
    for _ in range(k):
        g = sum(1 << i for i in range(n) if rng.random() < dens)
        gens.append(g)
    return closure(gens)


if __name__ == "__main__":
    rng = random.Random(3)
    for tsel in ("greedy", "arbitrary"):
        for delta in (0.1, 0.3):
            if tsel == "arbitrary" and delta == 0.1:
                continue
            viol, mono_viol, tested, worst = 0, 0, 0, (9, None)
            for _ in range(500):
                n = rng.randint(4, 7)
                fam = rand_family(n, rng)
                if len(fam) < 3:
                    continue
                r = analyse(fam, n, delta, tsel, rng)
                if r is None:
                    continue
                N, B, h, q, s47, mono = r
                tested += 1
                if mono < -1e-9:
                    mono_viol += 1
                if s47.min() < -1e-9:
                    viol += 1
                if s47.min() < worst[0]:
                    worst = (s47.min(), (n, sorted(fam), N, B, np.round(h, 4), np.round(q, 4)))
            print(f"[{tsel}, delta={delta}] families tested={tested}  Thm47 violations={viol}  mono violations={mono_viol}  worst slack={worst[0]:.5f}")
            if worst[0] < -1e-9:
                n, fam, N, B, h, q = worst[1]
                print(f"   worst example: n={n} |F|={len(fam)} N={N} B={B:.4f}\n   h={h}\n   q={q}")
            sys.stdout.flush()
