import numpy as np
import math
import random
import time
from itertools import combinations

def union_closure(gens):
    """Compute union closure of a list/set of integer bitmasks (always includes 0 if desired, or exact closure)."""
    fam = set(gens)
    # Iteratively add pairwise unions
    frontier = list(fam)
    while frontier:
        new_elems = set()
        fam_list = list(fam)
        for a in frontier:
            for b in fam_list:
                u = a | b
                if u not in fam:
                    new_elems.add(u)
        if not new_elems:
            break
        fam |= new_elems
        frontier = list(new_elems)
    return fam

def union_closure_fast(gens):
    """Fast union closure using bitwise operations."""
    fam = set()
    for g in gens:
        if g not in fam:
            to_add = {g}
            for x in fam:
                to_add.add(x | g)
            fam |= to_add
    return fam

def compute_ordered_entropy_score(fam_arr, n, tie_mode="worst"):
    """
    Given numpy int64 array fam_arr of bitmasks of a union-closed family (size >= 2),
    compute:
      score = sum_{i=1}^n (H(A_i | A_{<i}) / H(A)) * p_i
    where coordinates are ordered by p_1 >= p_2 >= ... >= p_n.
    Also computes:
      - max_p = p_1
      - cond_score: sum_i E_{A_{<i}}[h(q_i) * q_i] / H(A)  (local conditional version)
    """
    N = len(fam_arr)
    if N <= 1:
        return 1.0, 1.0, 1.0, []
    H_total = math.log2(N)
    # Frequencies for each bit
    counts = np.zeros(n, dtype=np.int64)
    for b in range(n):
        counts[b] = np.count_nonzero((fam_arr >> b) & 1)
    ps = counts / N

    # Active bits (0 < counts < N); constant bits have H = 0 anyway
    # Sort descending by p_i; for ties, we can test default or worst
    order = sorted(range(n), key=lambda b: (-counts[b], b))

    def eval_order(ord_list):
        # Partition indices into equivalence classes by prefix A_{<i}
        # Represent prefix by integer code
        codes = np.zeros(N, dtype=np.int64)
        score_num = 0.0
        cond_num = 0.0
        h_list = []
        for idx, b in enumerate(ord_list):
            bit = (fam_arr >> b) & 1
            # Group by codes
            # Since codes are compressed to 0..K-1:
            K = int(codes.max()) + 1
            tot = np.bincount(codes, minlength=K)
            ones = np.bincount(codes, weights=bit, minlength=K)
            # Compute H(A_b | prefix)
            h_cond = 0.0
            hq_cond = 0.0
            for c in range(K):
                t = tot[c]
                if t <= 1:
                    continue
                o = ones[c]
                if o == 0 or o == t:
                    continue
                q = o / t
                hq = -q * math.log2(q) - (1.0 - q) * math.log2(1.0 - q)
                w = t / N
                h_cond += w * hq
                hq_cond += w * hq * q
            h_list.append(h_cond)
            score_num += h_cond * ps[b]
            cond_num += hq_cond
            # Update codes for next step
            new_raw = codes * 2 + bit
            # Compress codes
            _, codes = np.unique(new_raw, return_inverse=True)
        return score_num / H_total, cond_num / H_total, h_list

    score, cond_score, h_list = eval_order(order)
    if tie_mode == "worst":
        # Check if there are ties among active bits; try reversing tied blocks
        # Group by counts
        blocks = []
        for b in order:
            if not blocks or counts[blocks[-1][0]] != counts[b]:
                blocks.append([b])
            else:
                blocks[-1].append(b)
        has_tie = any(len(bl) > 1 for bl in blocks)
        if has_tie:
            # Try reversed tie order and 5 random tie shuffles
            rev_order = [b for bl in blocks for b in reversed(bl)]
            s2, c2, h2 = eval_order(rev_order)
            if s2 < score:
                score, cond_score, h_list = s2, c2, h2
            for _ in range(5):
                shuf = []
                for bl in blocks:
                    bl2 = list(bl)
                    random.shuffle(bl2)
                    shuf.extend(bl2)
                s2, c2, h2 = eval_order(shuf)
                if s2 < score:
                    score, cond_score, h_list = s2, c2, h2
    return score, cond_score, float(ps.max()), order

def is_union_closed(fam_set):
    lst = list(fam_set)
    for i in range(len(lst)):
        a = lst[i]
        for j in range(i + 1, len(lst)):
            if (a | lst[j]) not in fam_set:
                return False
    return True

def find_join_irreducibles(fam_list):
    """Return list of elements J in fam_list that are NOT the union of two strictly smaller elements in fam_list."""
    # Sort by popcount
    fam_sorted = sorted(fam_list, key=lambda x: x.bit_count())
    ji = []
    for idx, x in enumerate(fam_sorted):
        # Compute union of all strictly smaller subsets of x in fam_sorted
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

def upset_family_from_poset(edges, n):
    """Given directed edges u -> v meaning u < v in poset on 0..n-1, return all upsets as bitmasks."""
    # Compute transitive closure: up[u] = bitmask of {v : v >= u}
    up = [1 << i for i in range(n)]
    for _ in range(n):
        changed = False
        for u, v in edges:
            if (up[u] | up[v]) != up[u]:
                up[u] |= up[v]
                changed = True
        if not changed:
            break
    # Generate all upsets by union closure of principal upsets {up[u]} plus empty set
    gens = [0] + up
    return union_closure_fast(gens)

def run_tests():
    random.seed(42)
    np.random.seed(42)
    min_score = 1.0
    min_cond_score = 1.0
    min_info = None
    min_cond_info = None

    def check(fam_set, n, label):
        nonlocal min_score, min_cond_score, min_info, min_cond_info
        if len(fam_set) <= 1:
            return 1.0
        arr = np.fromiter(fam_set, dtype=np.int64)
        score, cond_score, max_p, order = compute_ordered_entropy_score(arr, n, tie_mode="worst")
        if score < min_score - 1e-12:
            min_score = score
            min_info = (label, n, len(fam_set), score, cond_score, max_p, sorted(fam_set)[:20])
            print(f"[NEW MIN SCORE] {score:.8f} (cond={cond_score:.6f}, max_p={max_p:.4f}, |F|={len(fam_set)}, n={n}) :: {label}")
        if cond_score < min_cond_score - 1e-12:
            min_cond_score = cond_score
            min_cond_info = (label, n, len(fam_set), score, cond_score, max_p)
            print(f"[NEW MIN COND ] {cond_score:.8f} (score={score:.6f}, max_p={max_p:.4f}, |F|={len(fam_set)}, n={n}) :: {label}")
        return score

    print("=== 1. Bipartite & General Posets (Distributive Lattices) ===")
    for trial in range(400):
        a = random.randint(2, 7)
        b = random.randint(2, 7)
        n = a + b
        if n > 13:
            continue
        p_edge = random.uniform(0.15, 0.9)
        edges = []
        for u in range(b): # bottom
            for v in range(b, n): # top
                if random.random() < p_edge:
                    edges.append((u, v))
        fam = upset_family_from_poset(edges, n)
        check(fam, n, f"bipartite_poset(b={b},a={a},p={p_edge:.2f})")

    # Regular / incidence posets (graph edges as bottom, vertices as top; and reverse!)
    for nv in range(4, 9):
        # Complete graph K_nv incidence poset (subsets of edges <= 10)
        all_edges = list(combinations(range(nv), 2))
        for k_e in range(3, min(len(all_edges)+1, 10)):
            chosen = random.sample(all_edges, k_e)
            n = nv + k_e
            if n > 14:
                continue
            # edges on bottom, vertices on top
            pe1 = []
            for idx, (u, v) in enumerate(chosen):
                pe1.append((idx, k_e + u))
                pe1.append((idx, k_e + v))
            fam1 = upset_family_from_poset(pe1, n)
            check(fam1, n, f"graph_incidence_E_below_V(nv={nv},ne={k_e})")
            # vertices on bottom, edges on top
            pe2 = []
            for idx, (u, v) in enumerate(chosen):
                pe2.append((u, nv + idx))
                pe2.append((v, nv + idx))
            fam2 = upset_family_from_poset(pe2, n)
            check(fam2, n, f"graph_incidence_V_below_E(nv={nv},ne={k_e})")

    # Random DAG posets
    for trial in range(500):
        n = random.randint(4, 12)
        p_edge = random.uniform(0.1, 0.7)
        edges = [(i, j) for i in range(n) for j in range(i+1, n) if random.random() < p_edge]
        fam = upset_family_from_poset(edges, n)
        check(fam, n, f"random_poset(n={n},p={p_edge:.2f})")

    print("=== 2. High-Minimum-Set-Size Union-Closed Families (min |A| >= 3, 4) ===")
    for trial in range(600):
        n = random.randint(6, 11)
        min_sz = random.choice([3, 4])
        num_gens = random.randint(3, 14)
        gens = [0] if random.random() < 0.7 else []
        for _ in range(num_gens):
            sz = random.randint(min_sz, min(n-1, min_sz + 2))
            bits = random.sample(range(n), sz)
            m = 0
            for b in bits:
                m |= (1 << b)
            gens.append(m)
        fam = union_closure_fast(gens)
        if len(fam) <= 2048:
            check(fam, n, f"high_min_sz(n={n},min_sz={min_sz},g={num_gens})")

    print("=== 3. Duals of Subspaces (F_2^d) & Matroids / Closure Systems ===")
    # Subspaces of F_2^3 (on 7 nonzero points -> intersection closed -> complement is union closed)
    for d in [3, 4]:
        pts = list(range(1, 1 << d)) # 2^d - 1 points
        m = len(pts)
        # Enumerate all subspaces of F_2^d
        subspaces = set()
        # Generate by 0, 1, 2, ... basis vectors
        subspaces.add(0)
        # BFS adding basis vectors
        queue = [frozenset()]
        seen_sub = {frozenset()}
        while queue:
            S = queue.pop()
            for x in pts:
                if x not in S:
                    # span(S U {x})
                    newS = set(S) | {x}
                    for y in S:
                        newS.add(y ^ x)
                    fs = frozenset(newS)
                    if fs not in seen_sub:
                        seen_sub.add(fs)
                        queue.append(fs)
        full_mask = (1 << m) - 1
        ic_fam = set()
        for fs in seen_sub:
            mask = 0
            for i, p in enumerate(pts):
                if p in fs:
                    mask |= (1 << i)
            ic_fam.add(mask)
        uc_fam = {full_mask ^ mask for mask in ic_fam}
        assert is_union_closed(uc_fam), "Dual of subspaces must be UC!"
        check(uc_fam, m, f"dual_subspaces_F2^{d}")
        # Also without full set or without empty set? Removing empty set preserves UC!
        uc_fam_no0 = uc_fam - {0}
        check(uc_fam_no0, m, f"dual_subspaces_F2^{d}_no_empty")

    print("=== 4. Adversarial Gluing F = A U ({x} + B) ===")
    # Take B = 2^{n-1} and various adversarial A (and nested!)
    for n in range(4, 10):
        B_full = set(range(1 << (n - 1)))
        top_bit = 1 << (n - 1)
        for trial in range(100):
            # Random UC A inside 2^{n-1}
            ng = random.randint(1, n)
            gens = [0]
            for _ in range(ng):
                gens.append(random.randint(1, (1 << (n - 1)) - 1))
            A = union_closure_fast(gens)
            F = A | {top_bit | b for b in B_full}
            check(F, n, f"glue_A_with_full_cube(n={n},|A|={len(A)})")

    print("=== 5. Greedy Join-Irreducible Pruning + Lattice-Space Simulated Annealing ===")
    # Start from 2^n (n=5,6,7,8) and greedily / SA prune join-irreducible elements!
    for n in [4, 5, 6, 7, 8]:
        for restart in range(25 if n <= 6 else 12):
            fam = set(range(1 << n))
            cur_arr = np.fromiter(fam, dtype=np.int64)
            cur_score, _, _, _ = compute_ordered_entropy_score(cur_arr, n, tie_mode="default")
            # First do a random number of random JI removals to escape cube symmetry
            n_init = random.randint(1, min(len(fam) - 3, 40))
            for _ in range(n_init):
                jis = find_join_irreducibles(list(fam))
                if not jis or len(fam) <= 3:
                    break
                # Pick a random JI (preferring larger or smaller randomly)
                j = random.choice(jis)
                fam.remove(j)
            cur_arr = np.fromiter(fam, dtype=np.int64)
            cur_score, _, _, _ = compute_ordered_entropy_score(cur_arr, n, tie_mode="default")
            check(fam, n, f"ji_init(n={n},r={restart})")

            # Now greedy descent + SA on JI removals AND adding compatible sets
            T = 0.02
            steps = 80 if n <= 6 else 40
            for step in range(steps):
                jis = find_join_irreducibles(list(fam))
                if not jis or len(fam) <= 3:
                    break
                # Sample up to 12 candidate removals (or all if small)
                cands = jis if len(jis) <= 12 else random.sample(jis, 12)
                best_j = None
                best_s = 2.0
                for j in cands:
                    fam.remove(j)
                    arr = np.fromiter(fam, dtype=np.int64)
                    s, _, _, _ = compute_ordered_entropy_score(arr, n, tie_mode="default")
                    fam.add(j)
                    if s < best_s:
                        best_s = s
                        best_j = j
                if best_s < cur_score or random.random() < math.exp((cur_score - best_s) / max(T, 1e-6)):
                    fam.remove(best_j)
                    cur_score = best_s
                    if cur_score < min_score + 0.005:
                        check(fam, n, f"ji_SA(n={n},r={restart},step={step})")
                else:
                    # Try adding a random element and closing if size stays small
                    x = random.randint(0, (1 << n) - 1)
                    if x not in fam:
                        new_fam = union_closure_fast(list(fam) + [x])
                        if len(new_fam) <= (1 << n):
                            arr = np.fromiter(new_fam, dtype=np.int64)
                            s, _, _, _ = compute_ordered_entropy_score(arr, n, tie_mode="default")
                            if s < cur_score + 0.005:
                                fam = new_fam
                                cur_score = s
                                if cur_score < min_score + 0.005:
                                    check(fam, n, f"ji_SA_add(n={n},r={restart},step={step})")
                T *= 0.96

    print("\n================ SUMMARY ================")
    print("Global min score (ordered):", min_info)
    print("Global min cond_score     :", min_cond_info)

if __name__ == "__main__":
    t0 = time.time()
    run_tests()
    print(f"Done in {time.time()-t0:.2f}s")
