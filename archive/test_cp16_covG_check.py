import math, numpy as np

def h_s(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

def closure(gens):
    S = set(gens)
    while True:
        lst = list(S)
        new = set(S)
        for a in lst:
            for b in lst: new.add(a | b)
        if len(new) == len(S): return sorted(S)
        S = new

def eval_covG_mix(F, n, theta=0.02381):
    # Exact joint distribution J_theta^(i) of (A_{<i}, B_{<i}) under causal mix(theta) along perm (0..n-1)!
    # Note: E_{J^(i)}[(1 - Y_i) h(X_i)] = (1 - p_i) H_i - Cov_{G_{<i}}(p(nu_G), H(nu_G))!
    # Wait: check that!
    #   E_{J}[(1 - Y) h(X)] = E_G[ E_{nu_G}[1 - Y] * E_{nu_G}[h(X)] ] = E_G[(1 - p(nu_G)) H(nu_G)]
    #   = (1 - p_i) H_i - Cov_G(p(nu_G), H(nu_G))!
    # So Cov_G(p(nu_G), H(nu_G)) = (1 - p_i) H_i - E_J[(1 - Y_i) h(X_i)] = E_J[Y_i h(X_i)] - p_i H_i!!
    # EXACT IN 1 LINE!! NO NEED TO INTEGRATE OVER G!!
    # Wait: E_J[Y_i h(X_i)] - p_i H_i = Cov_J(Y_i, h(X_i))!!
    N = len(F)
    # Build prefix tree probs
    probs = np.zeros(1 << n, dtype=float)
    for x in F: probs[x] = 1.0 / N

    # Compute conditional probs cond_p[i][pref] for pref in 0..(2^i - 1)
    cond_p = []
    marg_p = []
    for i in range(n):
        m = 1 << i
        # sum over bits >= i
        # reshape probs into (2^{n-i-1}, 2, 2^i) where bit 0 is LSB!
        arr = probs.reshape(1 << (n - 1 - i), 2, m).sum(axis=0)  # (2, m)
        tot = arr[0] + arr[1]
        cp = np.where(tot > 0, arr[1] / np.where(tot > 0, tot, 1.0), 0.0)
        cond_p.append(cp)
        marg_p.append(tot)

    # Track J over prefixes of length i: shape (2^i, 2^i)
    J = np.array([[1.0]], dtype=float)
    tot_cov = 0.0
    tot_H = 0.0
    tot_hr = 0.0
    tot_bopp_rhs = 0.0
    p_list = []
    for i in range(n):
        cp = cond_p[i]
        mp = marg_p[i]
        hi = np.array([h_s(x) for x in cp])
        pi = float(np.sum(mp * cp))
        Hi = float(np.sum(mp * hi))
        p_list.append(pi)
        tot_H += Hi
        # E_J[Y_i * h(X_i)]
        EYh = float(np.sum(J * hi[:, None] * cp[None, :]))
        cov_i = EYh - pi * Hi
        tot_cov += cov_i

        # Also check exact LHS = E_J[h(r_theta(X_i, Y_i))] and Boppana-40 RHS = E_J[0.5*((1-Y)h(X) + (1-X)h(Y))]
        X = cp[:, None]; Y = cp[None, :]
        R = theta * np.maximum(X, Y) + (1.0 - theta) * (X + Y - X * Y)
        hr = np.vectorize(h_s)(R)
        tot_hr += float(np.sum(J * hr))
        tot_bopp_rhs += float(np.sum(J * 0.5 * ((1.0 - Y) * hi[:, None] + (1.0 - X) * hi[None, :])))

        # Advance J to length i+1 using mix(theta)
        p11 = theta * np.minimum(X, Y) + (1.0 - theta) * (X * Y)
        p00 = theta * (1.0 - np.maximum(X, Y)) + (1.0 - theta) * ((1.0 - X) * (1.0 - Y))
        p10 = X - p11
        p01 = Y - p11
        m = 1 << i
        Jn = np.zeros((2 * m, 2 * m), dtype=float)
        Jn[:m, :m] = J * p00
        Jn[:m, m:] = J * p01
        Jn[m:, :m] = J * p10
        Jn[m:, m:] = J * p11
        J = Jn

    return tot_cov, tot_H, tot_cov / max(tot_H, 1e-12), max(p_list)

print("=== TEST: SIGN OF sum_i Cov_{G_{<i}}(p(nu_G), H(nu_G)) ON ALL 3-BIT & RANDOM 4,5,6-BIT UC FAMILIES ===", flush=True)
# All 3-bit UC families
max_cov3 = -99.0; pos3 = 0; cnt3 = 0; wf3 = None
for mask in range(1, 1 << 8):
    F = [x for x in range(8) if (mask >> x) & 1]
    if len(F) < 2: continue
    S = set(F)
    if not all((a | b) in S for a in F for b in F): continue
    cnt3 += 1
    c, H, rat, pm = eval_covG_mix(F, 3, theta=0.02381)
    if c > 1e-10: pos3 += 1
    if rat > max_cov3: max_cov3 = rat; wf3 = (F, c, H, pm)
print(f"  3-bit ALL UC ({cnt3}): pos={pos3}/{cnt3} | max Cov/H = {max_cov3:+.6f} | worst={wf3}", flush=True)

rng = np.random.default_rng(2026)
for n, trials in [(4, 300), (5, 250), (6, 150)]:
    pos = 0; max_rat = -99.0; wf = None
    for _ in range(trials):
        k = int(rng.integers(2, n + 4))
        gens = [0] + [int(rng.integers(1, 1 << n)) for _ in range(k)]
        F = closure(gens)
        if len(F) < 2: continue
        c, H, rat, pm = eval_covG_mix(F, n, theta=0.02381)
        if c > 1e-10: pos += 1
        if rat > max_rat: max_rat = rat; wf = (len(F), c, H, pm)
    print(f"  {n}-bit random UC ({trials}): pos={pos}/{trials} | max Cov/H = {max_rat:+.6f} | worst={wf}", flush=True)
