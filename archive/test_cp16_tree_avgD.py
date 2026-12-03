import math, numpy as np

def D_s(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return x * (1.0 - x) * math.log2((1.0 - x) / x)

# Test 1: Inverted binary tree of depth d (nodes 0..2^d-2; node 0 is TOP/MAXIMAL, children of i are 2i+1, 2i+2).
# Wait: filters (upward-closed sets): if node v is in filter F, its parent is in F!
# Number of filters of subtree rooted at depth h:
#   N_0 = 2 (leaf: empty or {leaf})
#   N_h = 1 (root not in F -> entire subtree empty) + N_{h-1}^2 (root in F -> two independent subtrees!)
# Wait: let's check if filters are union-closed!
#   Union of two upward-closed sets is upward-closed! YES!
#   And every node has a distinct principal filter, so it's 100% SEPARATING!
# Let's compute E_pi[D_pi] / H(U) via Monte Carlo random permutations (using exact tree DP for conditional marginals!!).

def tree_count_and_marginals(n_nodes, children, fixed):
    # fixed[v] in {-1 (free), 0, 1}
    # Compute exact number of valid filters for each subtree:
    # cnt0[v] = # valid extensions in subtree(v) with v = 0 (requires all descendants = 0!)
    # cnt1[v] = # valid extensions in subtree(v) with v = 1
    cnt0 = [0] * n_nodes
    cnt1 = [0] * n_nodes
    for v in range(n_nodes - 1, -1, -1):
        # Can v be 0? Only if fixed[v] != 1 and all children can be 0
        c0 = 1 if fixed[v] != 1 else 0
        if c0:
            for ch in children[v]:
                c0 *= cnt0[ch]
        cnt0[v] = c0
        # Can v be 1? Only if fixed[v] != 0
        c1 = 1 if fixed[v] != 0 else 0
        if c1:
            for ch in children[v]:
                c1 *= (cnt0[ch] + cnt1[ch])
        cnt1[v] = c1
    return cnt0, cnt1

def prob_v_is_1(v, n_nodes, parent, children, fixed, cnt0, cnt1):
    # Probability v=1 given fixed, in a tree where parent(u) must be 1 if u=1!
    # Wait: if we force v=1, all ancestors of v must be 1!
    # Easier: top-down DP!
    # Let P[v] = P(v = 1 | fixed).
    # For root 0: P[0] = cnt1[0] / (cnt0[0] + cnt1[0]).
    # For child u of p: given p=1, u=1 with prob cnt1[u] / (cnt0[u] + cnt1[u]); given p=0, u=0!
    # So P[u] = P[p] * (cnt1[u] / (cnt0[u] + cnt1[u]))!
    # WAIT A SECOND! That's EXACT AND O(depth)!!
    P = [0.0] * n_nodes
    tot0 = cnt0[0] + cnt1[0]
    P[0] = cnt1[0] / tot0 if tot0 > 0 else 0.0
    for u in range(1, n_nodes):
        p = parent[u]
        tot = cnt0[u] + cnt1[u]
        P[u] = P[p] * (cnt1[u] / tot) if tot > 0 else 0.0
    return P

def test_kary_tree(k, depth, trials=400, seed=42):
    # Build complete k-ary tree of height `depth` (depth=0 is 1 node)
    children = []
    parent = []
    # BFS construction
    nodes_at_level = [[0]]
    parent.append(-1)
    children.append([])
    for d in range(depth):
        nxt = []
        for u in nodes_at_level[-1]:
            for _ in range(k):
                idx = len(parent)
                parent.append(u)
                children.append([])
                children[u].append(idx)
                nxt.append(idx)
        nodes_at_level.append(nxt)
    n_nodes = len(parent)
    fixed0 = [-1] * n_nodes
    c0, c1 = tree_count_and_marginals(n_nodes, children, fixed0)
    N_tot = c0[0] + c1[0]
    H_tot = math.log2(N_tot)
    P0 = prob_v_is_1(0, n_nodes, parent, children, fixed0, c0, c1)

    rng = np.random.default_rng(seed)
    D_vals = []
    for _ in range(trials):
        perm = rng.permutation(n_nodes)
        fixed = [-1] * n_nodes
        # Sample a uniform valid filter A from the tree!
        # Top-down sampling:
        A = [0] * n_nodes
        c0_t, c1_t = c0, c1
        A[0] = 1 if rng.random() < c1_t[0] / (c0_t[0] + c1_t[0]) else 0
        for u in range(1, n_nodes):
            if A[parent[u]] == 0:
                A[u] = 0
            else:
                A[u] = 1 if rng.random() < c1_t[u] / (c0_t[u] + c1_t[u]) else 0
        # Now reveal bits in order perm and accumulate D(P(v=1 | A_{<t}))!
        d_acc = 0.0
        for v in perm:
            c0_cur, c1_cur = tree_count_and_marginals(n_nodes, children, fixed)
            P_cur = prob_v_is_1(v, n_nodes, parent, children, fixed, c0_cur, c1_cur)
            pv = P_cur[v]
            d_acc += D_s(pv)
            fixed[v] = A[v]
        D_vals.append(d_acc)
    mean_D = float(np.mean(D_vals))
    se_D = float(np.std(D_vals) / math.sqrt(trials))
    print(f"k={k} depth={depth} n={n_nodes:3d} H={H_tot:8.3f} p_max={max(P0):.4f} p_min={min(P0):.4f} | E[D]={mean_D:+.4f}+/-{se_D:.4f} | ratio={mean_D/H_tot:+.4f}", flush=True)

print("=== INVERTED k-ARY TREES (ROOT AT TOP, LEAVES AT BOTTOM) ===", flush=True)
for k, depth in [(2, 2), (2, 3), (2, 4), (2, 5), (3, 2), (3, 3), (4, 2), (4, 3), (5, 2)]:
    test_kary_tree(k, depth, trials=300)

# ALSO TEST FLIPPED k-ARY TREES (ROOT AT BOTTOM = MINIMAL ELEMENT, LEAVES AT TOP = MAXIMAL ELEMENTS)!
# Wait: in a flipped tree, if u is in filter F, ALL DESCENDANTS of u are in F!
# So a filter in the flipped tree = complement of a filter in the inverted tree!
# WAIT A SECOND!! Complementing all bits sends D(x) -> D(1-x) = -D(x), so E_pi[D_pi] JUST FLIPS SIGN!
# WAIT A SECOND!! Check if the inverted k-ary tree has NEGATIVE E_pi[D_pi], because then the FLIPPED k-ary tree has POSITIVE E_pi[D_pi]!!
