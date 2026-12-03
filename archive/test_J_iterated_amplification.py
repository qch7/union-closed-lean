import math, numpy as np

def h2(p):
    if p <= 0.0 or p >= 1.0: return 0.0
    return -p*math.log2(p) - (1.0-p)*math.log2(1.0-p)

def C_pair_np(a, b, n):
    if n == 0: return 0.0
    h = 1 << (n - 1)
    a0, a1 = a[:h], a[h:]
    b0, b1 = b[:h], b[h:]
    pa = a1.sum(); pb = b1.sum()
    mx = max(pa, pb); mn = min(pa, pb)
    res = h2(mx)
    if 1.0 - mx > 1e-15:
        res += (1.0 - mx) * C_pair_np(a0 / (1.0 - pa), b0 / (1.0 - pb), n - 1)
    if pb - pa > 1e-15:
        res += (pb - pa) * C_pair_np(a0 / (1.0 - pa), b1 / pb, n - 1)
    if pa - pb > 1e-15:
        res += (pa - pb) * C_pair_np(a1 / pa, b0 / (1.0 - pb), n - 1)
    if mn > 1e-15:
        res += mn * C_pair_np(a1 / pa, b1 / pb, n - 1)
    return res

def H_np(a):
    p = a[a > 1e-15]
    return float(-np.sum(p * np.log2(p)))

# Enumerate ALL 3-bit UC families (size >= 2)
uc_fams = []
for mask in range(1, 256):
    elems = [u for u in range(8) if (mask >> u) & 1]
    if len(elems) < 2: continue
    ok = True
    for x in elems:
        for y in elems:
            if not ((mask >> (x | y)) & 1):
                ok = False; break
        if not ok: break
    if ok:
        v = np.zeros(8)
        for x in elems: v[x] = 1.0 / len(elems)
        uc_fams.append((elems, v))

M = len(uc_fams)
H = np.array([H_np(v) for _, v in uc_fams])
P = np.zeros((M, 3))
for i, (_, v) in enumerate(uc_fams):
    for j in range(3):
        P[i, j] = sum(v[u] for u in range(8) if (u >> (2 - j)) & 1)
C = np.zeros((M, M))
for i in range(M):
    for j in range(i, M):
        c = C_pair_np(uc_fams[i][1], uc_fams[j][1], 3)
        C[i, j] = C[j, i] = c

# TEST 1: MULTI-STEP / ARBITRARY-DEPTH TREE OVER 3-BIT UC LEAVES!
# Look at what we can build in the K -> infty tensor-limit over the 113 3-bit UC families:
# Any distribution in our recursive tree class is represented by a NODE with:
#   - marginal vector p in [0,1]^3 (ignoring prefix bits, OR tracking max_prefix_p)
#   - entropy H_node (per copy K)
#   - C_to_pool[j] = comonotonic C(node, node_j) per copy K!
# WAIT A SECOND!!
# For a general binary tree whose leaves are copies of the 113 3-bit UC families,
# IF we combine two existing nodes A and B with weight q in (0, 1) on a new prefix bit:
#   Node N = (1-q) delta_0 \otimes A + q delta_1 \otimes B
#   Valid iff C(A, B) <= min(H(A), H(B)) (strict if q < 0.5)!
#   Its entropy per copy is H(N) = (1-q) H(A) + q H(B)
#   Its marginals on the 3 leaf bits are p(N) = (1-q) p(A) + q p(B)
#   Its max prefix bit marginal is max(q, (1-q)*pref_A, q*pref_B) -- actually wait:
#   the prefix bits of A and B live on DIFFERENT subtrees if we use fresh bits, or the SAME bit!
#   If we put A and B on the SAME depth-d prefix bit structure, wait:
#   if A has prefix depth d_A and B has prefix depth d_B, adding a fresh root bit gives:
#   - root bit marginal = q
#   - if we align their existing prefix bits, marginal is (1-q)*p_pref(A) + q*p_pref(B)!
#   AND WHAT IS C(N, D) per copy K for any other node D = delta_0 \otimes D (aligned at bit=0)?!
#   C(N, D) = (1-q) C(A, D) + q C(B, D)!!
#   HOLD ON! What if we just grow a pool of valid single-order J_n tensor-limit nodes iteratively
#   (beam search keeping the lowest max_p nodes + diverse low-p nodes) for 6 generations?!

# Represent each node by a weight vector w in Delta_M (over the 113 UC families),
# PLUS exact H = w @ H_uc, P = w @ P_uc, and C_vec[u] = C(node, uc_u) = w @ C (WAIT: ONLY if aligned with delta_0 on prefix!).
# Actually, for ANY node N built by right-comb / aligned-0 gluing:
#   Suppose N = (1-q) delta_0 \otimes A + q delta_1 \otimes B,
#   and we glue N against a single UC leaf Z (placed on 0^d, i.e., delta_0^d \otimes Z)!
#   Then C(delta_0^d \otimes Z, N) = (1-q) C(delta_0^{d-1} \otimes Z, A) + q C(delta_0^{d-1} \otimes Z, B) = w_N @ C[:, Z]!!
#   EXACTLY LINEAR IN w_N!!
#   WHOA!! THAT MEANS ANY RIGHT-COMB / LEFT-LEAF TREE HAS EXACT C(Z, N) = sum_u w_N[u] C(Z, u)!!
# Let's test iteratively building deeper trees (depth 1, 2, 3, 4, 5, 6) with EXACT comonotonic C(N1, N2)!!

# Actually let's do EXACT tree nodes where each node is a tree over the 113 UC families!
# Even simpler: maintain a pool of nodes, each storing:
#   - p_leaf (3,)
#   - H_val (float)
#   - max_pref_p (float)
#   - C_row (exact C to every other node in the pool!)
#   Wait: when we form N = (1-q) delta_0 \otimes A + q delta_1 \otimes B (where A, B are in the pool,
#   and we pad all EXISTING nodes D in the pool with delta_0 at the new root bit?! Wait: if we pad D with delta_0,
#   then C(delta_0 \otimes D, N) = (1-q) C(D, A) + q C(D, B)!!
#   AND if we pad D with delta_1, then C(delta_1 \otimes D, N) = (1-q) C(D, A) + q C(D, B) TOO?
#   CHECK: for a = 1, b = q: mx = 1, mn = q, (1-mx)=0, (a-b)=1-q, so C(delta_1 \otimes D, N) = (1-q) C(D, A) + q C(D, B)!!
#   WAIT A SECOND!!
#   CHECK THAT IDENTITY!!
#   For ANY q in [0, 1] and ANY D:
#     C(delta_0 \otimes D, (1-q)delta_0 \otimes A + q delta_1 \otimes B) = h(q) + (1-q)C(D,A) + q C(D,B)!
#     C(delta_1 \otimes D, (1-q)delta_0 \otimes A + q delta_1 \otimes B) = h(1) + (1-q)C(D,A) + q C(D,B) = (1-q)C(D,A) + q C(D,B)!
#   BOTH GIVE THE **EXACT** LINEAR COMBINATION (1-q)C(D,A) + q C(D,B) PER COPY K!!
#   OH!! MY!! GOD!! THAT MEANS IF EACH NEW GLUING USES A FRESH PREFIX BIT (WHERE OLD NODES HAVE BIT=0),
#   THE PAIRWISE C-MATRIX EXTENDS **EXACTLY LINEARLY**!!
#   AND THE MARGINAL OF THAT FRESH PREFIX BIT IS JUST q (OR <= q IF WE GLUE LATER WITH WEIGHT < 1)!!

# LET'S RUN THIS EXACT ITERATED AMPLIFICATION ENGINE RIGHT NOW!!
nodes_p = [P[i].copy() for i in range(M)]
nodes_H = [float(H[i]) for i in range(M)]
nodes_pref = [0.0 for _ in range(M)] # max marginal among all internal prefix bits of this subtree
nodes_desc = [f"UC{i}" for i in range(M)]
# C_mat[u, v] = exact per-copy C between node u and node v (assuming fresh prefix bits = 0 on the other!)
C_mat = C.copy()

print("=== ITERATED EXACT SINGLE-ORDER J_n AMPLIFICATION (OVER 3-BIT UC LEAVES) ===")
print(f"Gen 0 (3-bit UC leaves): min max_p = {min(p.max() for p in nodes_p):.6f}")

for gen in range(1, 7):
    L = len(nodes_p)
    # Find best new glued nodes N = (1-q) delta_0 \otimes A + q delta_1 \otimes B
    # Validity: C_mat[A, B] <= min(H_A, H_B) - 1e-9 (strict if q < 0.5, or <= if q >= 0.5)
    # Wait: even if C_mat[A, B] == min(H_A, H_B), we can take q >= 0.5; if strict <, ANY q in (0, 1) works!
    # Marginals of N:
    #   leaf marginals: (1-q)*p_A + q*p_B
    #   new root bit: q
    #   old prefix bits of A (padded with 0 on B): (1-q)*pref_A
    #   old prefix bits of B (padded with 0 on A): q*pref_B
    #   SO max_pref(N) = max(q, (1-q)*pref_A, q*pref_B)!
    cands = []
    # Also check Symmetrized Product at q = 0.5 across ALL valid pairs (even with C <= (H_A+H_B)/2)!
    best_sym_gen = 9.0
    for a in range(L):
        Ha = nodes_H[a]; pa = nodes_p[a]; pra = nodes_pref[a]
        for b in range(L):
            if a == b: continue
            Hb = nodes_H[b]; pb = nodes_p[b]; prb = nodes_pref[b]
            cab = C_mat[a, b]
            # Check Symmetrized Product
            if cab <= 0.5 * (Ha + Hb) + 1e-12:
                # wait: for Symmetrized Product on (A, B), prefix bits of A and B are on separate bits
                # (padded with 0), so avg marginal of old prefix bits is <= 0.5!
                sv = float(np.maximum(0.5 * (pa + pb), 0.0).max())
                if sv < best_sym_gen: best_sym_gen = sv
            # Check valid gluing for J_n
            if cab > min(Ha, Hb) + 1e-12: continue
            strict = (cab < min(Ha, Hb) - 1e-9)
            q_lo = 0.02 if strict else 0.50
            # Find best q in [q_lo, 0.98] minimizing max(q, (1-q)*pra, q*prb, max_c ((1-q)*pa[c] + q*pb[c]))
            # Quick exact grid + intersections
            qs = np.linspace(q_lo, 0.98, 25)
            # Also add exact optimal q for leaf marginals
            best_q = q_lo; best_mp = 9.0
            for q in qs:
                pl = (1.0 - q) * pa + q * pb
                mp = max(q, (1.0 - q) * pra, q * prb, float(pl.max()))
                if mp < best_mp:
                    best_mp = mp; best_q = q
            # Also add a few diverse q's (low leaf[0], low leaf[1], low leaf[2])
            if best_mp < 0.55:
                cands.append((best_mp, a, b, best_q))
            # For diversity, also keep low-C / skewed-marginal mixes!
            for c_idx in range(3):
                # minimize pl[c_idx] while keeping q <= 0.48 if strict
                q_try = q_lo if pb[c_idx] > pa[c_idx] else (0.48 if strict else 0.50)
                pl = (1.0 - q_try) * pa + q_try * pb
                mp = max(q_try, (1.0 - q_try) * pra, q_try * prb, float(pl.max()))
                if mp < 0.65:
                    cands.append((mp + 0.1 * pl[c_idx], a, b, q_try))

    # Deduplicate and pick top 25 best new nodes!
    cands.sort(key=lambda x: x[0])
    added = 0
    new_nodes = []
    for _, a, b, q in cands:
        pl = (1.0 - q) * nodes_p[a] + q * nodes_p[b]
        Hn = (1.0 - q) * nodes_H[a] + q * nodes_H[b]
        prn = max(q, (1.0 - q) * nodes_pref[a], q * nodes_pref[b])
        # Check not duplicate of existing p + H
        dup = False
        for p_ex, H_ex in zip(nodes_p, nodes_H):
            if np.max(np.abs(p_ex - pl)) < 1e-3 and abs(H_ex - Hn) < 1e-3:
                dup = True; break
        if not dup:
            for p_ex, H_ex, _, _, _, _ in new_nodes:
                if np.max(np.abs(p_ex - pl)) < 1e-3 and abs(H_ex - Hn) < 1e-3:
                    dup = True; break
        if dup: continue
        new_nodes.append((pl, Hn, prn, a, b, q))
        added += 1
        if added >= 30: break

    if not new_nodes:
        print(f"Gen {gen}: no new nodes added.")
        break

    # Extend C_mat!
    K_new = len(new_nodes)
    C_new = np.zeros((L + K_new, L + K_new))
    C_new[:L, :L] = C_mat
    # First fill (old, new)
    for idx_n, (pl, Hn, prn, a, b, q) in enumerate(new_nodes):
        row = (1.0 - q) * C_mat[:, a] + q * C_mat[:, b]
        C_new[:L, L + idx_n] = row
        C_new[L + idx_n, :L] = row
    # Then fill (new, new): since each new node has its OWN fresh prefix bit = 0 on all others:
    # C(N1, N2) = (1-q1)(1-q2)C(A1,A2) + (1-q1)q2 C(A1,B2) + q1(1-q2)C(B1,A2) + q1 q2 C(B1,B2)!!
    # CHECK: wait! If N1 has fresh bit r1 (which is 0 on N2) and N2 has fresh bit r2 (which is 0 on N1),
    # then at bit r1: N1 has q1, N2 has 0 => (1-q1)C(A1, N2) + q1 C(B1, N2)
    # and at bit r2: A1 has 0, N2 has q2 => (1-q2)C(A1, A2) + q2 C(A1, B2)!!
    # YES!! EXACT BILINEAR EXTENSION!!
    for i1, (_, _, _, a1, b1, q1) in enumerate(new_nodes):
        for i2, (_, _, _, a2, b2, q2) in enumerate(new_nodes):
            val = ((1-q1)*(1-q2)*C_mat[a1, a2] + (1-q1)*q2*C_mat[a1, b2]
                   + q1*(1-q2)*C_mat[b1, a2] + q1*q2*C_mat[b1, b2])
            C_new[L + i1, L + i2] = val
    C_mat = C_new
    for pl, Hn, prn, a, b, q in new_nodes:
        nodes_p.append(pl); nodes_H.append(Hn); nodes_pref.append(prn)
        nodes_desc.append(f"({1-q:.2f}*{a}+{q:.2f}*{b})")

    # Report best!
    mps = [max(nodes_pref[u], float(nodes_p[u].max())) for u in range(len(nodes_p))]
    bi = int(np.argmin(mps))
    print(f"Gen {gen} (pool={len(nodes_p)}): MIN max_p = {mps[bi]:.6f} | pref={nodes_pref[bi]:.4f}, p_leaf={np.round(nodes_p[bi],5)} | best SymProd = {best_sym_gen:.6f}")
