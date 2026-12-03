import numpy as np
import math
import random
import time

def eval_superlevel_integral(fam_arr, n):
    """
    Exact computation of:
      score = (1 / H(A)) * int_0^1 H(A_{S_t}) dt
            = p_n + sum_{k=1}^{n-1} (p_k - p_{k+1}) * H(A_1,...,A_k) / H(A)
    Uses exact superlevel sets S_t = {i : p_i >= t} so tie-breaking is automatically exact!
    """
    N = len(fam_arr)
    if N <= 1:
        return 1.0, 1.0, 1.0
    H_total = math.log2(N)
    counts = np.array([np.count_nonzero((fam_arr >> b) & 1) for b in range(n)], dtype=np.int64)
    # Distinct positive counts in descending order
    uniq_cnts = sorted(set(int(c) for c in counts if c > 0), reverse=True)
    if not uniq_cnts:
        return 0.0, 0.0, 0.0
    max_p = uniq_cnts[0] / N
    min_pos_p = uniq_cnts[-1] / N

    # Accumulate bitmask of S_t as t drops through uniq_cnts
    mask = 0
    integral = 0.0
    for idx, c in enumerate(uniq_cnts):
        for b in range(n):
            if counts[b] == c:
                mask |= (1 << b)
        next_c = uniq_cnts[idx + 1] if idx + 1 < len(uniq_cnts) else 0
        dt = (c - next_c) / N
        # Compute H(fam_arr & mask)
        proj = fam_arr & mask
        _, cnt_vals = np.unique(proj, return_counts=True)
        probs = cnt_vals / N
        H_S = float(-np.sum(probs * np.log2(probs)))
        integral += dt * H_S
    return integral / H_total, max_p, min_pos_p

def union_closure_fast(gens):
    fam = set()
    for g in gens:
        if g not in fam:
            to_add = {g}
            for x in fam:
                to_add.add(x | g)
            fam |= to_add
    return fam

def is_boolean_cube_up_to_twins(fam_set, n):
    """Check if fam_set is isomorphic to 2^k (up to constant bits and twin bits)."""
    N = len(fam_set)
    if N == 0 or (N & (N - 1)) != 0:
        return False
    # Check if every pair of distinct bit-columns (non-constant, non-twin) is independent?
    # Simpler: project onto unique non-constant columns; check if size == 2^(#unique non-const cols)
    arr = np.fromiter(fam_set, dtype=np.int64)
    cols = set()
    for b in range(n):
        col = tuple(((arr >> b) & 1).tolist())
        if any(col) and not all(col):
            cols.add(col)
    return len(fam_set) == (1 << len(cols))

# 1. Check all exact-0.5 families on n=4
print("=== 1. Inspecting ALL exact-0.5 families on n=4 ===")
def enumerate_all_uc_families(n):
    M = 1 << n
    results = []
    chosen = []
    def dfs(y, cmask):
        if y < 0:
            if len(chosen) >= 2:
                results.append(tuple(chosen))
            return
        dfs(y - 1, cmask)
        ok = True
        for x in chosen:
            u = x | y
            if u != y and not ((cmask >> u) & 1):
                ok = False
                break
        if ok:
            chosen.append(y)
            dfs(y - 1, cmask | (1 << y))
            chosen.pop()
    dfs(M - 1, 0)
    return results

fams4 = enumerate_all_uc_families(4)
non_cube_half = 0
max_p_half_fams = []
for fam in fams4:
    arr = np.array(fam, dtype=np.int64)
    sc, mp, minp = eval_superlevel_integral(arr, 4)
    if abs(sc - 0.5) < 1e-12:
        if not is_boolean_cube_up_to_twins(fam, 4):
            non_cube_half += 1
            print("  NON-CUBE EXACT 0.5:", fam)
    if abs(mp - 0.5) < 1e-12 and not is_boolean_cube_up_to_twins(fam, 4):
        max_p_half_fams.append((fam, sc, mp, minp))

print(f"n=4: non-cube families with score==0.5: {non_cube_half}")
print(f"n=4: non-cube families with max_p==0.5: {len(max_p_half_fams)}")
for item in max_p_half_fams[:5]:
    print("  max_p=0.5 non-cube:", item)

# 2. Construct KNOWN classic families with max_p = 1/2 or close to 1/2!
# Wait: Can we construct a union-closed family on n=5, 6, 7 with max_p = 1/2 and NOT a cube?
# Try: take ALL subsets of [n] of size >= 3, plus some smaller sets? No, that has p > 1/2.
# Try: search on n=5, 6, 7, 8, 9, 10 specifically minimizing max_p + 0.3*(max_p - min_p) OR minimizing score directly!
print("\n=== 2. Targeted Search for Low max_p (close to 0.5) with Spread Frequencies ===")
random.seed(123)
np.random.seed(123)

def find_join_irreducibles(fam_list):
    fam_sorted = sorted(fam_list, key=lambda x: x.bit_count())
    ji = []
    for idx, x in enumerate(fam_sorted):
        sub_union = 0
        for j in range(idx):
            y = fam_sorted[j]
            if (y & x) == y:
                sub_union |= y
                if sub_union == x:
                    break
        if sub_union != x:
            ji.append(x)
    return ji

# Test 2A: Sub-cubes and almost-cubes on n=5..9 with JI pruning targeting LOW score AND non-cube!
best_noncube = (1.0, None)
best_any = (1.0, None)
best_maxp_noncube = (1.0, None)

for n in [5, 6, 7, 8]:
    for trial in range(40 if n <= 6 else 20):
        # Start from either full cube or random union-closed family
        if trial % 2 == 0:
            fam = set(range(1 << n))
        else:
            ng = random.randint(n, 2 * n)
            gens = [0] + [random.randint(1, (1 << n) - 1) for _ in range(ng)]
            fam = union_closure_fast(gens)
        # Do targeted SA minimizing score, with slight penalty for being a cube so we explore near-cubes!
        arr = np.fromiter(fam, dtype=np.int64)
        cur_sc, cur_mp, cur_minp = eval_superlevel_integral(arr, n)
        # Objective: minimize cur_sc, break ties by preferring cur_mp close to 0.5 and cur_minp < cur_mp
        def obj(sc, mp, minp, fset):
            if is_boolean_cube_up_to_twins(fset, n):
                return sc + 0.05 # push away from trivial cubes!
            return sc
        cur_obj = obj(cur_sc, cur_mp, cur_minp, fam)
        T = 0.015
        for step in range(90 if n <= 6 else 45):
            # Generate neighbors: either remove a JI or add a random mask and close
            cands = []
            if len(fam) > 3:
                jis = find_join_irreducibles(list(fam))
                sample_jis = jis if len(jis) <= 10 else random.sample(jis, 10)
                for j in sample_jis:
                    if j == 0 and random.random() < 0.7:
                        continue # mostly keep empty set
                    nf = fam - {j}
                    cands.append(nf)
            for _ in range(4):
                x = random.randint(1, (1 << n) - 1)
                if x not in fam:
                    nf = union_closure_fast(list(fam) + [x])
                    if len(nf) <= (1 << n):
                        cands.append(nf)
            if not cands:
                break
            best_cand = None
            best_cand_val = 10.0
            best_cand_stats = None
            for nf in cands:
                arr = np.fromiter(nf, dtype=np.int64)
                sc, mp, minp = eval_superlevel_integral(arr, n)
                if sc < best_any[0] - 1e-12:
                    best_any = (sc, (n, len(nf), sc, mp, minp, sorted(nf)[:16]))
                    print(f"  [ANY MIN] score={sc:.8f} mp={mp:.4f} minp={minp:.4f} |F|={len(nf)} n={n}")
                if not is_boolean_cube_up_to_twins(nf, n):
                    if sc < best_noncube[0] - 1e-12:
                        best_noncube = (sc, (n, len(nf), sc, mp, minp, sorted(nf)[:16]))
                        print(f"  [NON-CUBE MIN] score={sc:.8f} mp={mp:.4f} minp={minp:.4f} |F|={len(nf)} n={n}")
                    if mp < best_maxp_noncube[0] - 1e-12:
                        best_maxp_noncube = (mp, (n, len(nf), sc, mp, minp, sorted(nf)[:16]))
                        print(f"  [NON-CUBE LOW MAX_P] mp={mp:.6f} score={sc:.8f} minp={minp:.4f} |F|={len(nf)} n={n}")
                val = obj(sc, mp, minp, nf)
                if val < best_cand_val:
                    best_cand_val = val
                    best_cand = nf
                    best_cand_stats = (sc, mp, minp)
            if best_cand_val < cur_obj or random.random() < math.exp((cur_obj - best_cand_val) / max(T, 1e-5)):
                fam = best_cand
                cur_obj = best_cand_val
                cur_sc, cur_mp, cur_minp = best_cand_stats
            T *= 0.96

print("\n=== SUMMARY ===")
print("best_any         :", best_any)
print("best_noncube     :", best_noncube)
print("best_maxp_noncube:", best_maxp_noncube)
