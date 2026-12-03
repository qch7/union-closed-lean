import math, random
import numpy as np

# PART A: Verify G_{T,K} union-closedness on small explicit (T=3, K=1) and (T=3, K=2)!
def uc_check(F):
    S = set(F)
    for x in F:
        for y in F:
            if (x | y) not in S:
                return False
    return True

def build_GTK(T, K):
    # F0 = Chain(T) on T bits: 0, 1, 11, ..., 1^T (size T+1)
    # F0^K on TK bits (bits 0..TK-1): block blk (0..K-1) uses bits blk*T .. blk*T+T-1
    # Z bits: (T-1)*K bits (bits TK .. (2T-1)K - 1)
    # Control bit S: bit (2T-1)K
    # Level s of F1 (0 <= s <= T-1):
    #   On each of K blocks of Chain(T): bits 0..s are free, bits s+1..T-1 are ALL 1!
    #   On Z blocks 0..T-2 (each of size K): Z-blocks 0..s-1 are ALL 1, Z-blocks s..T-2 are free!
    #   WAIT: check F0^K | Level_s <= Level_s!
    #   In F0 = Chain(T): elements are 000, 100, 110, 111 (bit 0 >= bit 1 >= ... >= bit T-1).
    #   In Level_s: bits 0..s are FREE, bits s+1..T-1 are ALL 1.
    #   Union of ANY element of F0^K with ANY element of Level_s STILL has bits s+1..T-1 = ALL 1,
    #   and Z-blocks 0..s-1 = ALL 1 => STILL IN Level_s!!
    #   And Level_{s1} | Level_{s2} (s1 <= s2) has bits > s2 = ALL 1 (both have 1s there!),
    #   and Z-blocks < s2 = ALL 1 (Level_{s2} has 1s there!) => STILL IN Level_{s2}!!
    chain_elems = [(1 << r) - 1 for r in range(T + 1)] # bit 0 is highest marginal (T/(T+1)), bit T-1 is lowest (1/(T+1))
    # Build F0^K
    F0 = [0]
    for blk in range(K):
        F0 = [x | (e << (blk * T)) for x in F0 for e in chain_elems]
    nC = T * K
    nZ = (T - 1) * K
    bitS = 1 << (nC + nZ)
    F1 = set()
    for s in range(T):
        # Free bits in C: for each blk, bits 0..s -> (s+1)*K bits. Forced 1s: bits s+1..T-1.
        forced_C = 0
        free_C_pos = []
        for blk in range(K):
            for j in range(T):
                pos = blk * T + j
                if j > s:
                    forced_C |= (1 << pos)
                else:
                    free_C_pos.append(pos)
        forced_Z = 0
        free_Z_pos = []
        for zb in range(T - 1):
            for blk in range(K):
                pos = nC + zb * K + blk
                if zb < s:
                    forced_Z |= (1 << pos)
                else:
                    free_Z_pos.append(pos)
        free_pos = free_C_pos + free_Z_pos
        assert len(free_pos) == T * K
        base = forced_C | forced_Z | bitS
        for mask in range(1 << len(free_pos)):
            val = base
            for idx, p in enumerate(free_pos):
                if mask & (1 << idx):
                    val |= (1 << p)
            F1.add(val)
    F = F0 + list(F1)
    return F, nC + nZ + 1

F_test, n_test = build_GTK(3, 1)
print(f"G_(T=3, K=1): n={n_test}, |F|={len(F_test)}, 100% UNION-CLOSED? {uc_check(F_test)}")
F_test2, n_test2 = build_GTK(3, 2)
print(f"G_(T=3, K=2): n={n_test2}, |F|={len(F_test2)}, 100% UNION-CLOSED? {uc_check(F_test2)}")

# Check marginals of G_(3, 2):
m = len(F_test2)
counts = [sum(1 for x in F_test2 if x & (1 << i)) for i in range(n_test2)]
print("  G_(3,2) marginals by Chain bit j=0,1,2:", [round(counts[j]/m, 4) for j in range(3)],
      "Z bits:", [round(counts[6+j]/m, 4) for j in range(4)], "S:", round(counts[-1]/m, 4))

# PART B: Audit the CP17 n=6 U34 counterexample under 2-perm (pi + pi_rev) AND Theorem 35!
print("\n=== PART B: Re-finding & Auditing n=6 U34 counterexample under 2-perm Thm34 & Thm35 ===")
def h(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

def compute_deltas_perm(F_arr, n, perm):
    # Exact Delta_k(perm) using the exact cancellation identity!
    # Also compute per-node Theorem 35 violations!
    # Reorder columns by perm
    A = F_arr[:, perm]
    N = len(A)
    deltas = []
    thm35_max_viol = -1e9
    thm35_opt_max_viol = -1e9
    # Group by prefixes of length k
    for k in range(n):
        # Find unique prefixes of length k
        if k == 0:
            groups = [A]
        else:
            keys = np.dot(A[:, :k], 1 << np.arange(k))
            order = np.argsort(keys)
            As = A[order]
            ks = keys[order]
            splits = np.flatnonzero(np.diff(ks)) + 1
            groups = np.split(As, splits)
        dk = 0.0
        for G in groups:
            ng = len(G)
            g0 = G[G[:, k] == 0]
            g1 = G[G[:, k] == 1]
            n0, n1 = len(g0), len(g1)
            if n0 == 0 or n1 == 0:
                continue
            xk = n1 / ng
            pg = ng / N
            # Comonotonic coupling of suffix (k+1..n-1) between g0 and g1!
            # Exact recursion: at step i > k, maintain joint distribution of pairs (bucket0, bucket1)
            # Wait: exact comonotonic coupling of two uniform distributions on g0 and g1!
            pairs = [(g0, g1, 1.0)]
            node_sum_max = 0.0
            node_sum_opt = 0.0
            for i in range(k + 1, n):
                next_pairs = []
                for b0, b1, w in pairs:
                    x0 = np.mean(b0[:, i])
                    y1 = np.mean(b1[:, i])
                    r_max = max(x0, y1)
                    r_opt = min(max(0.5, r_max), min(1.0, x0 + y1)) if r_max < 0.5 else r_max
                    # Wait: OPT is clip(0.5, max(x,y), min(1, x+y))
                    r_opt = max(r_max, min(0.5, min(1.0, x0 + y1)))
                    node_sum_max += w * (h(r_max) - h(y1))
                    node_sum_opt += w * (h(r_opt) - h(y1))
                    # Comonotonic split of (b0, b1) on bit i:
                    b0_0, b0_1 = b0[b0[:, i] == 0], b0[b0[:, i] == 1]
                    b1_0, b1_1 = b1[b1[:, i] == 0], b1[b1[:, i] == 1]
                    # U in [0, 1]: A=1 if U > 1-x0, B=1 if U > 1-y1
                    p00 = min(1.0 - x0, 1.0 - y1)
                    p11 = min(x0, y1)
                    p10 = max(0.0, x0 - y1)
                    p01 = max(0.0, y1 - x0)
                    if p00 > 1e-12: next_pairs.append((b0_0, b1_0, w * p00))
                    if p11 > 1e-12: next_pairs.append((b0_1, b1_1, w * p11))
                    if p10 > 1e-12: next_pairs.append((b0_1, b1_0, w * p10))
                    if p01 > 1e-12: next_pairs.append((b0_0, b1_1, w * p01))
                pairs = next_pairs
            dk += 2.0 * pg * xk * (1.0 - xk) * node_sum_max
            thm35_max_viol = max(thm35_max_viol, node_sum_max)
            thm35_opt_max_viol = max(thm35_opt_max_viol, node_sum_opt)
        deltas.append(dk)
    return deltas, thm35_max_viol, thm35_opt_max_viol

# Run quick SA at n=6 to capture 5 distinct U34 counterexamples and audit EACH under pi_rev and Thm35!
random.seed(123)
np.random.seed(123)
n = 6
all_vecs = np.array([[(x >> i) & 1 for i in range(n)] for x in range(1 << n)], dtype=np.int8)
found = []
for restart in range(25):
    sz = random.randint(15, 25)
    S = set(random.sample(range(64), sz))
    def score(Sset):
        arr = all_vecs[list(Sset)]
        pmax = np.max(np.mean(arr, axis=0))
        ds, _, _ = compute_deltas_perm(arr, n, list(range(n)))
        viol = max(0.0, max(ds))
        pen = max(0.0, pmax - 0.48) * 10.0
        return viol + pen, viol, pmax, ds
    cur, cv, cp, cds = score(S)
    for step in range(450):
        T = 0.02 * ((0.0002 / 0.02) ** (step / 450))
        nS = set(S)
        op = random.random()
        if op < 0.4 and len(nS) > 10:
            nS.remove(random.choice(list(nS)))
        elif op < 0.8 and len(nS) < 35:
            cand = random.randrange(64)
            if cand not in nS: nS.add(cand)
        else:
            nS.remove(random.choice(list(nS)))
            cand = random.randrange(64)
            while cand in nS: cand = random.randrange(64)
            nS.add(cand)
        ns, nv, npmax, nds = score(nS)
        if nv <= 1e-12 and npmax < 0.5:
            arr = all_vecs[list(nS)]
            ds_f, t35_f, t35opt_f = compute_deltas_perm(arr, n, list(range(n)))
            ds_r, t35_r, t35opt_r = compute_deltas_perm(arr, n, list(range(n-1, -1, -1)))
            found.append((len(nS), npmax, max(ds_f), max(ds_r), t35_f, t35opt_f, t35_r, t35opt_r))
            print(f"  FOUND U34 CE #{len(found)}: |F|={len(nS)}, pmax={npmax:.4f} | max(D_fwd)={max(ds_f):+.5f} | max(D_rev)={max(ds_r):+.5f} | Thm35_fwd={t35_f:+.4f} (OPT={t35opt_f:+.4f}) | Thm35_rev={t35_r:+.4f} (OPT={t35opt_r:+.4f})")
            break
        if ns <= cur or random.random() < math.exp((cur - ns) / T):
            S, cur = nS, ns
    if len(found) >= 5:
        break
print(f"Total n=6 U34 counterexamples audited: {len(found)}")
