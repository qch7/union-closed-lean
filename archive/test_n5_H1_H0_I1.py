import numpy as np
import math
import time
from numba import njit

@njit
def eval_H1_H0_I1(fam_arr, n):
    """
    Compute:
      H1: (1/H) * int_0^1 H(A_{S_t}) dt   (exact, tie-invariant!)
      H0: (1/H) * int_0^1 log2 |pi_{S_t}(F)| dt
      I1: (1/H) * sum_{i=1}^n E[h(q_i) * q_i]  (using descending p order)
    """
    N = len(fam_arr)
    if N <= 1:
        return 1.0, 1.0, 1.0, 1.0
    H_total = math.log2(float(N))
    counts = np.zeros(n, dtype=np.int64)
    for i in range(N):
        x = fam_arr[i]
        for b in range(n):
            if (x >> b) & 1:
                counts[b] += 1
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

    # H1 and H0 via superlevel sets
    mask = np.int64(0)
    int_1 = 0.0
    int_0 = 0.0
    proj = np.empty(N, dtype=np.int64)
    idx = 0
    while idx < n:
        c = counts[order[idx]]
        if c == 0:
            break
        while idx < n and counts[order[idx]] == c:
            mask |= (np.int64(1) << order[idx])
            idx += 1
        next_c = counts[order[idx]] if idx < n else 0
        dt = (c - next_c) / float(N)
        if dt > 0.0:
            for i in range(N):
                proj[i] = fam_arr[i] & mask
            proj.sort()
            H1 = 0.0
            nd = 0
            run = 1
            for i in range(1, N):
                if proj[i] == proj[i - 1]:
                    run += 1
                else:
                    nd += 1
                    p = run / float(N)
                    H1 -= p * math.log2(p)
                    run = 1
            nd += 1
            p = run / float(N)
            H1 -= p * math.log2(p)
            int_1 += dt * H1
            int_0 += dt * math.log2(float(nd))

    # I1: step through order bit by bit
    # Maintain prefix bitmask
    pref_mask = np.int64(0)
    keys = np.empty(N, dtype=np.int64)
    i1_sum = 0.0
    for step in range(n):
        b = order[step]
        if counts[b] == 0 or counts[b] == N:
            continue
        # Combine (fam_arr & pref_mask) and bit b: key = ((fam_arr & pref_mask) << 1) | bit_b
        for i in range(N):
            keys[i] = ((fam_arr[i] & pref_mask) << 1) | ((fam_arr[i] >> b) & 1)
        keys.sort()
        # Group by key >> 1
        i = 0
        while i < N:
            pref_val = keys[i] >> 1
            zeros = 0
            ones = 0
            while i < N and (keys[i] >> 1) == pref_val:
                if keys[i] & 1:
                    ones += 1
                else:
                    zeros += 1
                i += 1
            tot = zeros + ones
            if zeros > 0 and ones > 0:
                q = ones / float(tot)
                hq = -q * math.log2(q) - (1.0 - q) * math.log2(1.0 - q)
                i1_sum += (tot / float(N)) * hq * q
        pref_mask |= (np.int64(1) << b)

    return int_1 / H_total, int_0 / H_total, i1_sum / H_total, max_p

# Quick check: how many UC families on n=5 with symmetry breaking on the 5 coatoms (4-sets)?
# Wait: on n=5, the 5 coatoms are 30, 29, 27, 23, 15 (missing bits 0, 1, 2, 3, 4 respectively).
# By S_5 symmetry, we can assume the coatoms present in F are a PREFIX of [30, 29, 27, 23, 15],
# i.e. 6 choices of how many coatoms are in F (0, 1, 2, 3, 4, or 5)!
# Better yet, let's do a fast Numba DFS on n=5 with a cap of 500,000 families (or full if < 500,000? Let's time 100k!).
# Wait: first let's count Moore families on n=5 with full set 31 and empty set 0, AND test random deep sampling on n=5, 6, 7!

@njit
def scan_n5_sample(max_families):
    """
    Backtracking DFS over union-closed families on n=5 containing 0 and 31,
    breaking symmetry by fixing which coatoms (30,29,27,23,15) are included:
    wait - coatoms must be in canonical form: if 30 is absent then 29,27,23,15 can only be...
    Let's just enumerate in canonical order of coatoms (0..5 coatoms included, wait: that only breaks S_5 partially).
    Even better: run FULL DFS on the first 500,000 valid families from diverse coatom configurations!
    """
    n = 5
    M = 32
    # Order masks 30 down to 1 (31 is always in, 0 is always in -> union closure of remaining!)
    # Wait: if 31 is in and 0 is in, any UC family on [5] with 0 and 31 is a Moore family!
    # Let's test ALL 6 coatom counts k_co = 0,1,2,3,4,5 by fixing coatoms:
    # coatoms = [30, 29, 27, 23, 15] -> include first k_co, exclude rest!
    # For each k_co, collect up to max_families // 6 valid UC families via randomized-order DFS!
    min_H1 = 1.0
    min_H0 = 1.0
    min_I1 = 1.0
    worst_I1_fam = np.zeros(32, dtype=np.int64)
    worst_I1_len = 0
    worst_H1_fam = np.zeros(32, dtype=np.int64)
    worst_H1_len = 0
    total_checked = 0

    coatoms = np.array([30, 29, 27, 23, 15], dtype=np.int64)
    # Build remaining elements in decreasing order (excluding 31, 0, and coatoms)
    rem = np.empty(25, dtype=np.int64)
    ri = 0
    for y in range(29, 0, -1):
        if y != 30 and y != 29 and y != 27 and y != 23 and y != 15:
            rem[ri] = y
            ri += 1
    # Note: rem is in decreasing integer order, and every coatom is >= 15, while some rem elements are > 15 (e.g. 28,26,25,24,22,21,20,19,18,17,16)!
    # Be careful: if we fix coatoms BEFORE deciding rem, when adding y in rem we must check ALL chosen x (even if x < y? No, x|y >= y, and if x|y is a coatom we already decided all coatoms!).
    # Wait: what if y = 28 (11100) and x = 15 (01111)? 28 | 15 = 31 (already in!).
    # What if y = 24 (11000) and x = 3 (00011)? 24 | 3 = 27 (coatom, already decided!).
    # Since rem is in decreasing order and ALL elements > 15 that aren't coatoms are decided in decreasing order,
    # for any y in rem and any ALREADY chosen x:
    #   either x is a coatom (so x | y has popcount >= 4 -> either 31 or a coatom, BOTH ALREADY DECIDED!!),
    #   or x in rem with x > y (so x | y >= x > y, ALREADY DECIDED!!)!
    # THAT MEANS DECIDING COATOMS FIRST AND THEN rem IN DECREASING ORDER IS 100% SOUND AND EXACT!!

    for k_co in range(6):
        # Iterative DFS stack
        # state: depth d in 0..25, cmask (uint32), chosen array
        # Actually use simple stack of (depth, cmask, chosen_len, action)
        cap = max_families // 6
        checked_here = 0

        init_cmask = np.uint64((1 << 31) | 1) # 31 and 0 are in
        chosen = np.empty(32, dtype=np.int64)
        chosen[0] = 31
        chosen[1] = 0
        clen = 2
        for ci in range(k_co):
            c_el = coatoms[ci]
            init_cmask |= (np.uint64(1) << np.uint64(c_el))
            chosen[clen] = c_el
            clen += 1

        # DFS with explicit stack of length 26
        # branch[d] = 0 (haven't tried include), 1 (tried include, now try exclude), 2 (done)
        # Randomize branch order per node? No, deterministic DFS explores deeply; to get diversity, flip order by depth parity!
        stack_d = 0
        branch = np.zeros(26, dtype=np.int8)
        cmasks = np.zeros(26, dtype=np.uint64)
        clens = np.zeros(26, dtype=np.int64)
        cmasks[0] = init_cmask
        clens[0] = clen

        while stack_d >= 0:
            if checked_here >= cap:
                break
            if stack_d == 25:
                # Leaf! Evaluate chosen[:clens[25]]
                L = clens[25]
                arr = chosen[:L].copy()
                h1, h0, i1, mp = eval_H1_H0_I1(arr, 5)
                checked_here += 1
                total_checked += 1
                if h1 < min_H1 - 1e-12:
                    min_H1 = h1
                    worst_H1_len = L
                    for ii in range(L):
                        worst_H1_fam[ii] = arr[ii]
                if h0 < min_H0 - 1e-12:
                    min_H0 = h0
                if i1 < min_I1 - 1e-12:
                    min_I1 = i1
                    worst_I1_len = L
                    for ii in range(L):
                        worst_I1_fam[ii] = arr[ii]
                stack_d -= 1
                continue

            b_state = branch[stack_d]
            if b_state == 2:
                branch[stack_d] = 0
                stack_d -= 1
                continue

            branch[stack_d] = b_state + 1
            y = rem[stack_d]
            cm = cmasks[stack_d]
            cl = clens[stack_d]
            # Try include on b_state==0, exclude on b_state==1 (or alternate)
            try_inc = (b_state == 0)
            if try_inc:
                # Check compatibility with all chosen[:cl]
                ok = True
                for ii in range(cl):
                    u = chosen[ii] | y
                    if u != y and ((cm >> np.uint64(u)) & np.uint64(1)) == 0:
                        ok = False
                        break
                if ok:
                    chosen[cl] = y
                    cmasks[stack_d + 1] = cm | (np.uint64(1) << np.uint64(y))
                    clens[stack_d + 1] = cl + 1
                    branch[stack_d + 1] = 0
                    stack_d += 1
            else:
                cmasks[stack_d + 1] = cm
                clens[stack_d + 1] = cl
                branch[stack_d + 1] = 0
                stack_d += 1

    return total_checked, min_H1, min_H0, min_I1, worst_H1_fam[:worst_H1_len], worst_I1_fam[:worst_I1_len]

t0 = time.time()
tot, mh1, mh0, mi1, wh1, wi1 = scan_n5_sample(180000)
print(f"Checked {tot} union-closed families on n=5 in {time.time()-t0:.2f}s")
print(f"  min H1 = {mh1:.10f}, worst_H1 = {wh1}")
print(f"  min H0 = {mh0:.10f}")
print(f"  min I1 = {mi1:.10f}, worst_I1 = {wi1}")
