import numpy as np
import math
import random
import time
from numba import njit

@njit
def superlevel_score_numba(fam_arr, n):
    N = len(fam_arr)
    if N <= 1:
        return 1.0, 1.0, 1.0
    H_total = math.log2(float(N))
    counts = np.zeros(n, dtype=np.int64)
    for i in range(N):
        x = fam_arr[i]
        for b in range(n):
            if (x >> b) & 1:
                counts[b] += 1
    # Sort bits descending by counts using simple insertion sort (n <= 20)
    order = np.arange(n, dtype=np.int64)
    for i in range(1, n):
        key = order[i]
        kc = counts[key]
        j = i - 1
        while j >= 0 and counts[order[j]] < kc:
            order[j + 1] = order[j]
            j -= 1
        order[j + 1] = key

    max_p = counts[order[0]] / float(N)
    min_pos_p = max_p
    for i in range(n):
        c = counts[order[i]]
        if c > 0:
            min_pos_p = c / float(N)

    # Compute integral over distinct positive counts
    mask = np.int64(0)
    integral = 0.0
    proj = np.empty(N, dtype=np.int64)
    idx = 0
    while idx < n:
        c = counts[order[idx]]
        if c == 0:
            break
        # Add all bits with count == c
        while idx < n and counts[order[idx]] == c:
            mask |= (np.int64(1) << order[idx])
            idx += 1
        next_c = counts[order[idx]] if idx < n else 0
        dt = (c - next_c) / float(N)
        if dt > 0.0:
            for i in range(N):
                proj[i] = fam_arr[i] & mask
            proj.sort()
            # Count runs
            H_S = 0.0
            run = 1
            for i in range(1, N):
                if proj[i] == proj[i - 1]:
                    run += 1
                else:
                    p = run / float(N)
                    H_S -= p * math.log2(p)
                    run = 1
            p = run / float(N)
            H_S -= p * math.log2(p)
            integral += dt * H_S
    return integral / H_total, max_p, min_pos_p

@njit
def union_closure_numba(gens, max_size):
    """Return sorted numpy array of union closure, or empty array if exceeds max_size."""
    # Use simple array + hash-like set? For max_size <= 2048, bitset if n <= 14!
    fam = np.empty(max_size, dtype=np.int64)
    sz = 0
    for g_idx in range(len(gens)):
        g = gens[g_idx]
        # Check if g in fam
        found = False
        for i in range(sz):
            if fam[i] == g:
                found = True
                break
        if not found:
            if sz >= max_size:
                return fam[:0]
            old_sz = sz
            fam[sz] = g
            sz += 1
            for i in range(old_sz):
                u = fam[i] | g
                # Check if u in fam[:sz]
                ex = False
                for j in range(sz):
                    if fam[j] == u:
                        ex = True
                        break
                if not ex:
                    if sz >= max_size:
                        return fam[:0]
                    fam[sz] = u
                    sz += 1
    return fam[:sz]

@njit
def union_closure_bitset(gens, n):
    """Exact fast union closure using boolean presence array of size 2^n (for n <= 14)."""
    M = 1 << n
    present = np.zeros(M, dtype=np.uint8)
    fam = np.empty(M, dtype=np.int64)
    sz = 0
    for gi in range(len(gens)):
        g = gens[gi]
        if present[g] == 0:
            old_sz = sz
            present[g] = 1
            fam[sz] = g
            sz += 1
            for i in range(old_sz):
                u = fam[i] | g
                if present[u] == 0:
                    present[u] = 1
                    fam[sz] = u
                    sz += 1
    return fam[:sz]

@njit
def is_union_closed_bitset(fam, n):
    M = 1 << n
    present = np.zeros(M, dtype=np.uint8)
    N = len(fam)
    for i in range(N):
        present[fam[i]] = 1
    for i in range(N):
        a = fam[i]
        for j in range(i + 1, N):
            if present[a | fam[j]] == 0:
                return False
    return True

@njit
def find_jis_numba(fam):
    """Find join-irreducible elements in fam."""
    N = len(fam)
    # Sort by popcount (actually integer value works too since y subset x => y <= x!)
    arr = np.sort(fam)
    jis = np.empty(N, dtype=np.int64)
    jsz = 0
    for i in range(N):
        x = arr[i]
        sub_u = np.int64(0)
        for j in range(i):
            y = arr[j]
            if (y & x) == y:
                sub_u |= y
                if sub_u == x:
                    break
        if sub_u != x:
            jis[jsz] = x
            jsz += 1
    return jis[:jsz]

@njit
def sa_search_numba(n, n_restarts, n_steps, seed, min_gen_bits=1):
    np.random.seed(seed)
    M = 1 << n
    best_sc = 1.0
    best_mp = 1.0
    best_sz = 0
    best_fam = np.empty(1, dtype=np.int64)
    # Also track best NON-0.5 (strictly < 0.5)
    for r in range(n_restarts):
        # Initialize
        mode = r % 4
        if mode == 0 and n <= 10:
            # Full cube minus a few random JIs
            fam = np.arange(M, dtype=np.int64)
            k_rem = np.random.randint(1, min(M - 3, 25))
            for _ in range(k_rem):
                jis = find_jis_numba(fam)
                if len(jis) == 0 or len(fam) <= 3:
                    break
                rem = jis[np.random.randint(0, len(jis))]
                if rem == 0 and len(jis) > 1:
                    continue
                nf = np.empty(len(fam) - 1, dtype=np.int64)
                p = 0
                for i in range(len(fam)):
                    if fam[i] != rem:
                        nf[p] = fam[i]
                        p += 1
                fam = nf
        elif mode == 1:
            # Random generators with popcount >= min_gen_bits
            ng = np.random.randint(3, min(20, 2 * n + 2))
            gens = np.empty(ng + 1, dtype=np.int64)
            gens[0] = 0
            for gi in range(ng):
                while True:
                    x = np.random.randint(1, M)
                    # count bits
                    cnt = 0
                    tmp = x
                    while tmp > 0:
                        cnt += tmp & 1
                        tmp >>= 1
                    if cnt >= min_gen_bits:
                        gens[gi + 1] = x
                        break
            fam = union_closure_bitset(gens, n)
        elif mode == 2:
            # Random upset + 0
            n_mins = np.random.randint(2, n + 4)
            mins = np.random.randint(1, M, size=n_mins)
            tmp = np.empty(M, dtype=np.int64)
            sz = 0
            tmp[sz] = 0
            sz += 1
            for x in range(1, M):
                for mi in range(n_mins):
                    if (x & mins[mi]) == mins[mi]:
                        tmp[sz] = x
                        sz += 1
                        break
            fam = tmp[:sz]
        else:
            # Intersection of two random UC families!
            ng1 = np.random.randint(3, n + 3)
            g1 = np.random.randint(0, M, size=ng1)
            f1 = union_closure_bitset(g1, n)
            ng2 = np.random.randint(3, n + 3)
            g2 = np.random.randint(0, M, size=ng2)
            f2 = union_closure_bitset(g2, n)
            pres = np.zeros(M, dtype=np.uint8)
            for i in range(len(f1)):
                pres[f1[i]] = 1
            tmp = np.empty(len(f2), dtype=np.int64)
            sz = 0
            for i in range(len(f2)):
                if pres[f2[i]] == 1:
                    tmp[sz] = f2[i]
                    sz += 1
            if sz < 2:
                fam = f1
            else:
                fam = tmp[:sz]

        cur_sc, cur_mp, _ = superlevel_score_numba(fam, n)
        if cur_sc < best_sc:
            best_sc = cur_sc
            best_mp = cur_mp
            best_sz = len(fam)
            best_fam = fam.copy()
            if best_sc < 0.5 - 1e-12:
                return best_sc, best_mp, best_sz, best_fam

        T = 0.015
        for step in range(n_steps):
            # Decide move: 65% JI remove, 35% add element + close
            do_rem = (np.random.random() < 0.65) and (len(fam) > 3)
            if do_rem:
                jis = find_jis_numba(fam)
                if len(jis) == 0:
                    continue
                rem = jis[np.random.randint(0, len(jis))]
                nf = np.empty(len(fam) - 1, dtype=np.int64)
                p = 0
                for i in range(len(fam)):
                    if fam[i] != rem:
                        nf[p] = fam[i]
                        p += 1
            else:
                x = np.random.randint(0, M)
                gens = np.empty(len(fam) + 1, dtype=np.int64)
                for i in range(len(fam)):
                    gens[i] = fam[i]
                gens[len(fam)] = x
                nf = union_closure_bitset(gens, n)
                if len(nf) == len(fam):
                    continue

            nsc, nmp, _ = superlevel_score_numba(nf, n)
            if nsc < best_sc:
                best_sc = nsc
                best_mp = nmp
                best_sz = len(nf)
                best_fam = nf.copy()
                if best_sc < 0.5 - 1e-12:
                    return best_sc, best_mp, best_sz, best_fam

            # Objective slightly prefers escaping exact 0.5 cubes? Only if nsc > 0.5
            # Actually pure score minimization + SA noise
            diff = nsc - cur_sc
            if diff <= 0.0 or np.random.random() < math.exp(-diff / max(T, 1e-6)):
                fam = nf
                cur_sc = nsc
            T *= 0.985
    return best_sc, best_mp, best_sz, best_fam

# Warmup
print("Warming up Numba JIT...")
_ = sa_search_numba(5, 2, 10, 1, 1)

print("\n=== Running High-Speed Numba Adversarial SA across n = 5..12 ===")
for n, restarts, steps, mgb in [
    (5, 800, 150, 1),
    (6, 600, 150, 1),
    (6, 400, 150, 3),
    (7, 400, 150, 1),
    (7, 400, 150, 3),
    (8, 250, 120, 1),
    (8, 250, 120, 3),
    (9, 120, 100, 1),
    (9, 120, 100, 3),
    (10, 60, 80, 1),
    (10, 60, 80, 3),
    (11, 25, 50, 3),
    (12, 15, 40, 4),
]:
    t0 = time.time()
    bsc, bmp, bsz, bfam = sa_search_numba(n, restarts, steps, 1000 + n * 17 + mgb, mgb)
    ok = is_union_closed_bitset(bfam, n)
    print(f"n={n:2d} (min_gen={mgb}): min_score={bsc:.10f}, max_p={bmp:.6f}, |F|={bsz:4d}, valid_UC={ok}, time={time.time()-t0:.2f}s")
    if bsc < 0.5 - 1e-10:
        print("  !!! COUNTEREXAMPLE FOUND !!!", bfam[:30])
        break
