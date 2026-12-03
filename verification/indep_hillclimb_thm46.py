"""Adversarial hill-climb on Theorem 46 (pure entropy statement). Looks for a joint law of n bits and delta where
   hbar < (1-(1-k/N)^(N/m)) * (1/N) sum_{j<m} h_j + (1-k/N)*delta   for some 1<=m,k<=N-1."""
import itertools, random, sys
import numpy as np


def ent(v):
    v = v[v > 1e-15]
    return float(-(v * np.log2(v)).sum())


def slack(w, n, delta):
    """min over (m,k) of hbar - rhs ; None if N<2."""
    size = 1 << n
    tab = np.zeros(size)
    idx = np.arange(size)
    for S in range(size):
        key = idx & S
        agg = np.bincount(key, weights=w, minlength=size)
        tab[S] = ent(agg)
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
        T.append(bj)
        S |= 1 << bj
    N = len(T)
    if N < 2:
        return None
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
    worst = 9.0
    for m in range(1, N):
        for k in range(1, N):
            rhs = (1 - (1 - k / N) ** (N / m)) * sum(hk[:m]) / N + (1 - k / N) * delta
            worst = min(worst, hbar - rhs)
    return worst


rng = np.random.default_rng(7)
overall = {}
for n in (4, 5):
    for delta in (0.05, 0.15, 0.3):
        best = 9.0
        for restart in range(25):
            lg = rng.normal(size=1 << n) * 2
            w = np.exp(lg); w /= w.sum()
            cur = slack(w, n, delta)
            tries = 0
            while cur is None and tries < 50:
                lg = rng.normal(size=1 << n) * 2
                w = np.exp(lg); w /= w.sum(); cur = slack(w, n, delta); tries += 1
            if cur is None:
                continue
            for it in range(500):
                lg2 = lg + rng.normal(size=1 << n) * rng.choice([0.05, 0.3, 1.0])
                w2 = np.exp(lg2); w2 /= w2.sum()
                s = slack(w2, n, delta)
                if s is not None and s < cur:
                    lg, cur = lg2, s
            best = min(best, cur)
        print(f"n={n} delta={delta}: minimal slack found (hbar - rhs) = {best:.6f}  {'<-- VIOLATION' if best < -1e-9 else ''}")
        sys.stdout.flush()
