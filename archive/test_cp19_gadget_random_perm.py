import numpy as np
from scipy.optimize import minimize
from itertools import permutations

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

c42 = 0.3828852599668
th_star = 0.10604564474

def r_th(x, y, th):
    return th * np.maximum(x, y) + (1.0 - th) * (x + y - x * y)

# ==============================================================================
# TEST: Can ANY general k-bit distribution P on {0, 1}^k (representing P^{tensor D}!)
#   satisfy:
#     (1) Gear 1 (indep + mix(th*) on P, EXACT causal coupling OR even worst-case decoupled J=mu x mu!), AND
#     (2) Random-Perm Theorem 45 (expectation_only!) at EVERY subset-reveal rate t in [0, 1]:
#           sum_{S subset [k]} t^|S| (1-t)^{k-|S|} * E_{a_S}[ sum_{j not in S} (p_j(a_S) - c42) * H_j^{avg}(a_S) ] >= 0
#   with p_max < 0.383175260?!
# ==============================================================================

def precompute_k(k):
    N = 1 << k
    bits = np.array([[(x >> j) & 1 for j in range(k)] for x in range(N)], dtype=np.float64)
    perms = list(permutations(range(k)))
    # Precompute for each subset S (bitmask 0..N-1) and each a_S the indices of states matching (x & S) == a_S
    subset_groups = []
    for S in range(N):
        groups = {}
        for x in range(N):
            key = x & S
            groups.setdefault(key, []).append(x)
        missing = [j for j in range(k) if not ((S >> j) & 1)]
        subset_groups.append((S, S.bit_count(), missing, [np.array(v, dtype=np.int32) for v in groups.values()]))
    # For each subset S, also precompute average chain-rule entropy weights for each j not in S
    # Wait: for a fiber F_{a_S} on missing bits M = [k]\S, H_j^{avg}(a_S) = E_{pi of M}[ H(A_j | A_{pre_pi(j)}, a_S) ]
    # Notice: for any subset T subset [k] with j not in T, let E_cond(T, j) = E_{a_T}[ h(p_j(a_T)) ]!
    # Wait: for ANY fixed S and a_S:
    #   H_j^{avg}(a_S) = sum_{U subset M\{j}} (|U|!(|M|-1-|U|)!/|M|!) * E[ h(p_j(a_S, A_U)) | A_S = a_S ] !!
    # So we can compute EVERY subset-conditional marginal & entropy in ONE clean pass!
    return N, bits, perms, subset_groups

def eval_gadget(k, logits, pre, g1_mode="exact_causal", thm45_mode="random_perm_t", thetas=(0.0, th_star)):
    N, bits, perms, subset_groups = pre
    z = logits - np.max(logits)
    P = np.exp(z); P /= np.sum(P)
    H_tot = float(-np.sum(P * np.log2(np.maximum(P, 1e-30))))
    p_vec = P @ bits
    pmax = float(np.max(p_vec))

    # Precompute for every (S, j not in S) and every fiber group g of S:
    #   prob(g) = sum_{x in g} P[x], p_j(g) = sum_{x in g, bit_j=1} P[x] / prob(g), h_j(g) = h(p_j(g))
    # Also for exact_causal Gear 1: compute true H(A U_th B) for A, B ~ P along each perm (or symmetric average)!
    # Wait: for exact causal coupling along perm pi:
    #   We know H(A U_th B) <= H(P) for EVERY perm pi, AND ALSO the chain-rule lower bound:
    #   E_{J_th(pi)}[ h(r_th(X_j, Y_j)) ] <= H(P) (which is weaker than true H(A U_th B), so harder to violate!).
    #   Let's check the EXACT chain-rule bound (which is what Theorem 42 / Gear 1 uses!):
    #   Wait: for a k-bit distribution, we can compute EXACT chain-rule Gear 1 over ALL perms (average or all)!
    viol = 0.0
    if H_tot < 0.1:
        viol += (0.1 - H_tot)

    # First compute exact chain-rule Gear 1 averaged over all perms pi in S_k:
    # For each S (size m) and j not in S, if g1_mode == "decoupled":
    #   E_{mu_j x mu_j}[ h(r_th(X, Y)) ] where X = p_j(A_S)!
    # If g1_mode == "exact_causal":
    #   Compute exact causal coupling matrix Q_th(a, b) on {0,1}^k along perm pi (average over perms for symmetry)
    #   Wait: for k=2,3,4, exact causal coupling along a perm takes microseconds!
    from math import comb
    # Store fiber stats for every S:
    # fib_p[S] = array of (prob_g, p_vec_g) for each group g
    # Actually let's store for each (S, x) the conditional p_j(x & S) directly in an array p_cond[S, x, j]!
    p_cond = np.zeros((N, N, k), dtype=np.float64)
    h_cond = np.zeros((N, N, k), dtype=np.float64)
    for S, m, missing, groups in subset_groups:
        for g in groups:
            wg = P[g]
            W = float(np.sum(wg))
            if W <= 1e-15:
                continue
            pg = (wg @ bits[g]) / W
            p_cond[S, g, :] = pg
            h_cond[S, g, :] = h(pg)

    # Gear 1:
    if g1_mode == "decoupled":
        # Average over all perms pi in S_k: weight of (S, j) is 1 / (k * C(k-1, |S|))
        for th in thetas:
            E_th = 0.0
            for S, m, missing, groups in subset_groups:
                if m == k: continue
                w_m = 1.0 / (k * comb(k - 1, m))
                # Collect (prob_g, p_j(g)) across groups
                probs = np.array([np.sum(P[g]) for g in groups])
                for j in missing:
                    xs = np.array([p_cond[S, g[0], j] for g in groups])
                    # Decoupled J = mu x mu:
                    E_th += w_m * float(np.sum(np.outer(probs, probs) * h(r_th(xs[:, None], xs[None, :], th))))
            if E_th > H_tot:
                viol += (E_th - H_tot)
    elif g1_mode == "exact_causal_chain":
        # Exact causal coupling J_th(pi) averaged over all perms pi (or worst perm):
        # For each perm pi, propagate joint distribution J on prefixes (a_S, b_S)!
        # For k <= 4, N <= 16, J is at most 16x16! Super fast!
        for th in thetas:
            E_th_avg = 0.0
            for pi in perms:
                # Start at S = 0: J = [[1.0]] on single prefix 0
                S = 0
                J = {(0, 0): 1.0}
                E_pi = 0.0
                for j in pi:
                    bit_j = 1 << j
                    # Compute step contribution & next J
                    next_J = {}
                    for (a, b), prob in J.items():
                        if prob <= 1e-15: continue
                        # Find any representative x with x & S == a (Wait: a IS a valid prefix key;
                        # to get p_j(a), sum P over states matching a)
                        # Faster: pre-index! Even simpler: p_cond[S, a_rep, j], wait a itself might not be in g if P[a]=0!
                        pass
                # Actually let's do exact vectorized prefix coupling on all N states!
                # Represent J as (N, N) matrix? No, just track weights over groups!
                # Even cleaner: for causal coupling along pi, P(A_j, B_j | A_S=a, B_S=b) is exact!
            pass

    # Better: ALWAYS do exact_causal_chain cleanly using group indices!
    if g1_mode == "exact_causal_chain":
        # Map (S, key) -> (prob, p_vec)
        key_p = [{} for _ in range(N)]
        for S, m, missing, groups in subset_groups:
            for g in groups:
                key = int(g[0] & S)
                W = float(np.sum(P[g]))
                if W > 1e-15:
                    key_p[S][key] = (W, p_cond[S, g[0]])
        for th in thetas:
            E_th_tot = 0.0
            for pi in perms:
                S = 0
                J = {(0, 0): 1.0}
                E_pi = 0.0
                for j in pi:
                    bit_j = 1 << j
                    next_J = {}
                    for (ka, kb), w_ab in J.items():
                        if w_ab <= 1e-15: continue
                        x = key_p[S][ka][1][j]
                        y = key_p[S][kb][1][j]
                        r = th * max(x, y) + (1.0 - th) * (x + y - x * y)
                        E_pi += w_ab * float(h(r))
                        # Joint (A_j, B_j):
                        p11 = x + y - r
                        p10 = x - p11
                        p01 = y - p11
                        p00 = 1.0 - r
                        for da, db, pij in ((0, 0, p00), (0, bit_j, p01), (bit_j, 0, p10), (bit_j, bit_j, p11)):
                            if pij > 1e-15:
                                nk = (ka | da, kb | db)
                                next_J[nk] = next_J.get(nk, 0.0) + w_ab * pij
                    S |= bit_j
                    J = next_J
                E_th_tot += E_pi
            E_th_avg = E_th_tot / len(perms)
            if E_th_avg > H_tot:
                viol += (E_th_avg - H_tot)

    # Gear 2: Random-Perm Theorem 45!
    # For EVERY S (size m < k) and EVERY fiber a_S, compute:
    #   diff(S, a_S) = sum_{j not in S} (p_j(a_S) - c42) * H_j^{avg}(a_S)
    # Wait: what is H_j^{avg}(a_S)?
    #   H_j^{avg}(a_S) = sum_{U subset ([k]\S)\{j}} w(|U|, k-|S|) * E[ h(p_j(A_{S U U})) | A_S = a_S ]
    #   Notice: E_{a_S}[ (p_j(a_S) - c42) * H_j^{avg}(a_S) ]
    #         = sum_{U subset ([k]\S)\{j}} w(|U|, k-|S|) * E_X[ (p_j(X & S) - c42) * h(p_j(X & (S | U))) ] !!
    #   WHOA!! THAT'S ONE SINGLE VECTOR DOT PRODUCT WITH P!!
    if thm45_mode != "none":
        # Compute E_S := sum_{j not in S} E_X[ (p_j(X & S) - c42) * H_j^{avg}(X & S) ] for each S!
        # Wait: first compute for each S (m < k) and j not in S:
        #   H_j_avg_vec[S, :, j] = sum_{U subset ([k]\S)\{j}} (1 / (rem * C(rem-1, |U|))) * h_cond[S | U, :, j]
        # Then E_S[m] = sum_{|S|=m} E_X[ sum_{j not in S} (p_cond[S, X, j] - c42) * H_j_avg_vec[S, X, j] ]
        val_by_m = np.zeros(k, dtype=np.float64)
        for S, m, missing, groups in subset_groups:
            if m == k: continue
            rem = k - m
            # Iterate over all subsets U of missing
            # Wait: for each j in missing, iterate over U subset missing\{j}
            S_val = 0.0
            for j in missing:
                others = [u for u in missing if u != j]
                n_oth = len(others)
                H_j_avg = np.zeros(N, dtype=np.float64)
                for mask_u in range(1 << n_oth):
                    U = 0
                    sz_u = 0
                    for idx_o, bit_o in enumerate(others):
                        if (mask_u >> idx_o) & 1:
                            U |= (1 << bit_o)
                            sz_u += 1
                    wu = 1.0 / (rem * comb(rem - 1, sz_u))
                    H_j_avg += wu * h_cond[S | U, :, j]
                if thm45_mode == "per_fiber":
                    # Check EVERY fiber g of S!
                    pass
                S_val += float(np.dot(P, (p_cond[S, :, j] - c42) * H_j_avg))
            val_by_m[m] += S_val
        if thm45_mode == "random_perm_t":
            # Check sum_{m=0}^{k-1} t^m (1-t)^{k-m} * val_by_m[m] >= 0 for dense grid of t in [0, 1]!
            # Note: val_by_m[m] is ALREADY summed over all C(k, m) subsets S of size m!
            ts = np.linspace(0.0, 1.0, 21)
            for t in ts:
                poly = sum((t**m) * ((1.0 - t)**(k - m)) * val_by_m[m] for m in range(k))
                if poly < 0.0:
                    viol += (-poly)
        elif thm45_mode == "every_m":
            # Stronger: EVERY cut size m = 0..k-1 has avg >= 0!
            for m in range(k):
                if val_by_m[m] < 0.0:
                    viol += (-val_by_m[m])

    return pmax, viol, H_tot, p_vec, P

print("=== k-BIT GADGET P^{tensor D} UNDER GEAR 1 + RANDOM-PERM THEOREM 45 ===")
for k in [2, 3, 4]:
    pre = precompute_k(k)
    N = 1 << k
    for label, g1m, t45m in [
        ("SANITY: G1(decoup) ONLY",              "decoupled",          "none"),
        ("SANITY: G1(exact_causal) ONLY",        "exact_causal_chain", "none"),
        ("G1(decoup) + RandPerm-Thm45(t)",       "decoupled",          "random_perm_t"),
        ("G1(exact_causal) + RandPerm-Thm45(t)", "exact_causal_chain", "random_perm_t"),
        ("G1(exact_causal) + Every-m Thm45",     "exact_causal_chain", "every_m"),
    ]:
        rng = np.random.default_rng(777 + k)
        best_p = 1.0; best_H = 0.0
        n_rest = 14 if k <= 3 else 8
        for r in range(n_rest):
            z0 = rng.normal(0.0, 1.8, size=N)
            if r == 0:
                # F_sym-like seed: big mass on 11..1, Bern(0.30) on rest
                w_seed = np.array([0.30**bin(x).count("1") * 0.70**(k - bin(x).count("1")) for x in range(N)])
                w_seed[-1] += 0.14
                z0 = np.log(w_seed + 1e-9)
            def loss(z):
                pm, v, *_ = eval_gadget(k, z, pre, g1m, t45m)
                return pm + 400.0 * v + 40000.0 * v * v
            res = minimize(loss, z0, method='Powell', options={'maxiter': 150, 'ftol': 1e-8})
            pm, v, H, *_ = eval_gadget(k, res.x, pre, g1m, t45m)
            if v < 1e-6 and pm < best_p:
                best_p = pm; best_H = H
        print(f"  k={k} | {label:38s} | min pmax = {best_p:.7f} | H={best_H:.4f}", flush=True)
