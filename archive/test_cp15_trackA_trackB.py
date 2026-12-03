import math, itertools, numpy as np, torch

torch.set_num_threads(4)

def D_fn(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return x * (1.0 - x) * math.log2((1.0 - x) / x)

def closure(gens):
    S = set(gens)
    while True:
        new = set(S)
        lst = list(S)
        for a in lst:
            for b in lst:
                new.add(a | b)
        if len(new) == len(S):
            return sorted(S)
        S = new

def greedy_D_detail(F, n):
    w = np.ones(len(F), dtype=np.float64) / len(F)
    rem = list(range(n))
    groups = [list(range(len(F)))]
    step_vals = []
    perm = []
    for step in range(n):
        best_b = None; best_val = 1e9
        for b in rem:
            val = 0.0
            for grp in groups:
                sw = len(grp) / len(F)
                sw1 = sum(1 for idx in grp if (F[idx] >> b) & 1) / len(F)
                val += sw * D_fn(sw1 / sw)
            if val < best_val:
                best_val = val; best_b = b
        perm.append(best_b)
        rem.remove(best_b)
        step_vals.append(best_val)
        new_groups = []
        for grp in groups:
            g0 = [idx for idx in grp if not ((F[idx] >> best_b) & 1)]
            g1 = [idx for idx in grp if ((F[idx] >> best_b) & 1)]
            if g0: new_groups.append(g0)
            if g1: new_groups.append(g1)
        groups = new_groups
    return perm, step_vals

# ==============================================================================
# TRACK B1: FIND TIGHT UC FAMILIES (p_max == 0.5 or close to 0.5) FOR n=4,5,6!
# ==============================================================================
print("=== TRACK B1: STEP-BY-STEP GREEDY-D ON TIGHT (p_max <= 0.52) UC FAMILIES ===", flush=True)
# Construction of tight p_max = 0.5 UC families:
# 1. Any family F' on [m] with |F'| = 2^k, take {0} U ... Wait:
# Classic tight families:
# - Full cube {0,1}^n: p_i = 0.5 for all i.
# - Add a "heavy tail": take a UC family G on [k] with |G| = M, and take F = ({0} x G) U ({1} x ...)?
#   Specifically: F = {0} x G  U  {1} x {all_ones}? No, p_1 = 1/(M+1).
#   Wait: if G is UC on [n-1] and H subset G is a UC UPSET of G with |H| = |G|? No, |H| <= |G|.
#   Better: search over random UC families on n=4,5,6 and filter for p_max <= 0.52, PLUS
#   construct explicit p_max = 0.5 families by:
#   - Union of {0} + power set of {0,1}^k + extra elements?
#   - Product of tight families!
#   - Sub-cubes glued together! E.g. on n=5: take ALL subsets of {0,1,2} (size 8), plus {0,1,2,3,4} etc.
#   Wait: if F = {0,1}^k x {0}^{n-k} U ... no, that's just {0,1}^k.
#   How do you get a NON-TRIVIAL UC family with p_max = 0.5?
#   Take F_0 = {000, 100, 010, 110, 111} -> p = (3/5, 3/5, 1/5). Not 0.5.
#   Take ANY UC family G on n-1 bits with p_max(G) = 0.5?
#   Wait: Knill / Frankl tight families (e.g. on 4 bits: {0000, 0011, 0101, 0110, 0111, 1011, 1101, 1110, 1111} -> 9 sets, p=(4/9,6/9,...))
#   Let's generate 20,000 random UC families on n=5,6 and also do hill-climbing to MAXIMIZE Greedy-D!

rng = np.random.default_rng(999)
for n in [4, 5, 6]:
    # Generate 2000 diverse UC families and check:
    # (1) how many have ANY positive step_val in Greedy-D?
    # (2) what is max sum(step_vals) and max(step_vals)?
    # (3) among tight families (p_max <= 0.51), what is max Greedy-D?
    n_pos_step = 0
    max_step = -99.0
    max_sum = -99.0
    n_tight = 0
    max_tight_sum = -99.0
    tight_ex = None
    pos_step_ex = None
    for t in range(1500):
        k_gen = rng.integers(2, n + 4)
        prob = rng.uniform(0.15, 0.55)
        gens = [0] if rng.random() < 0.7 else []
        for _ in range(k_gen):
            x = 0
            for b in range(n):
                if rng.random() < prob: x |= (1 << b)
            gens.append(x)
        F = closure(gens)
        if len(F) < 2: continue
        ps = [sum((x >> b) & 1 for x in F) / len(F) for b in range(n)]
        pmax = max(ps)
        perm, svals = greedy_D_detail(F, n)
        ms = max(svals); ss = sum(svals)
        if ms > 1e-10:
            n_pos_step += 1
            if ms > max_step:
                max_step = ms
                pos_step_ex = (len(F), pmax, [round(v, 5) for v in svals], [round(p, 3) for p in ps])
        if ss > max_sum: max_sum = ss
        if pmax <= 0.51:
            n_tight += 1
            if ss > max_tight_sum:
                max_tight_sum = ss
                tight_ex = (len(F), pmax, [round(v, 5) for v in svals], [round(p, 3) for p in ps])
    print(f"  n={n}: max_sum={max_sum:+.8f} | any_pos_step={n_pos_step}/1500 (max_step={max_step:+.6f})", flush=True)
    if pos_step_ex:
        print(f"    worst pos_step: |F|={pos_step_ex[0]}, pmax={pos_step_ex[1]:.4f}, steps={pos_step_ex[2]}, ps={pos_step_ex[3]}", flush=True)
    if tight_ex:
        print(f"    tight (pmax<=0.51, count={n_tight}): max_sum={max_tight_sum:+.8f}, ex=|F|={tight_ex[0]}, pmax={tight_ex[1]:.4f}, steps={tight_ex[2]}", flush=True)

# ==============================================================================
# TRACK B2: ADVERSARIAL SIMULATED ANNEALING TO BREAK GREEDY-D AND MIN_pi D_pi ON n=5,6!
# ==============================================================================
print("\n=== TRACK B2: ADVERSARIAL SEARCH TO MAXIMIZE GREEDY-D ON n=5,6,7 ===", flush=True)
for n in [5, 6, 7]:
    best_gD = -99.0; best_F = None; best_ps = None
    for restart in range(40):
        # Start from random generators
        gens = [0] + [int(rng.integers(1, 1 << n)) for _ in range(rng.integers(3, n + 2))]
        F = closure(gens)
        _, svals = greedy_D_detail(F, n)
        cur = sum(svals)
        for it in range(80):
            # Mutate generators: add, remove, or flip bit
            g2 = list(gens)
            op = rng.integers(0, 3)
            if op == 0 and len(g2) < n + 6:
                g2.append(int(rng.integers(0, 1 << n)))
            elif op == 1 and len(g2) > 2:
                g2.pop(int(rng.integers(0, len(g2))))
            else:
                idx = int(rng.integers(0, len(g2)))
                g2[idx] ^= (1 << int(rng.integers(0, n)))
            F2 = closure(g2)
            if len(F2) < 2: continue
            _, svals2 = greedy_D_detail(F2, n)
            val2 = sum(svals2)
            if val2 >= cur or rng.random() < 0.08:
                gens = g2; F = F2; cur = val2
                if cur > best_gD:
                    best_gD = cur; best_F = F
                    best_ps = [round(sum((x >> b) & 1 for x in F) / len(F), 4) for b in range(n)]
    print(f"  n={n} (3200 SA mutations): MAX Greedy-D found = {best_gD:+.10f} (|F|={len(best_F)}, ps={best_ps})", flush=True)

# ==============================================================================
# TRACK A: 2-LEVEL ASYMPTOTIC TREE (K=1,2,3,4) FLOOR OF THEOREM 34 (PER-BIT Delta_k <= 0) + JAW 1!
# ==============================================================================
print("\n=== TRACK A: 2-LEVEL ASYMPTOTIC TREE FLOOR OF THEOREM 34 (PER-BIT Delta_k <= 0) + JAW 1 ===", flush=True)

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(xc * torch.log2(xc) + (1.0 - xc) * torch.log2(1.0 - xc))

def D_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return xc * (1.0 - xc) * torch.log2((1.0 - xc) / xc)

for K in [1, 2, 3, 4]:
    M = 1 << K
    bits = torch.tensor([[(x >> b) & 1 for b in range(K)] for x in range(M)], dtype=torch.float64)
    torch.manual_seed(42)
    B = 128
    l_raw = (torch.randn((B, M), dtype=torch.float64) * 1.8).requires_grad_(True)
    q_raw = (torch.randn((B, M), dtype=torch.float64) * 2.5).requires_grad_(True)
    opt = torch.optim.Adam([l_raw, q_raw], lr=0.05)
    best_p = 1.0; wit = None
    for step in range(800):
        opt.zero_grad()
        lam = torch.softmax(l_raw, dim=1)  # (B, M)
        q = torch.sigmoid(q_raw)           # (B, M)
        p_bot = (lam * q).sum(dim=1)
        p_top_max = (lam @ bits).max(dim=1).values
        obj_p = torch.maximum(p_bot, p_top_max)
        hq = h_t(q)
        H_bot = (lam * hq).sum(dim=1)

        # Conditional probabilities on top K bits
        cond_p = []
        pref_p = []
        for k in range(K):
            m = 1 << k
            pr = lam.view(B, 1 << (K - 1 - k), 2, m).sum(dim=1)
            p0 = pr[:, 0, :]; p1 = pr[:, 1, :]
            tot = p0 + p1
            pref_p.append(tot)
            cond_p.append(p1 / torch.clamp(tot, min=1e-15))

        # Theorem 34 on each top bit k = 0..K-1 (dominant O(m) term is the suffix term!)
        # For top bit k, splitting at k gives joint distribution W_k(s, t) over leaves s, t in {0,1}^K
        # normalized so sum_{s,t} W_k(s,t) = 2 * E[X_k (1-X_k)]!
        # Wait: O(m) term of Delta_k(pi) is:
        #   m * sum_{s,t} W_k(s,t) * (h(max(q_s, q_t)) - 0.5*(h(q_s) + h(q_t))) <= 0!
        # AND Theorem 34 on suffix bits (k >= K) gives:
        #   E[D(q_s)] <= 0 !! (WAIT A SECOND! Because suffix bits are conditionally independent given the leaf s!!)
        # WAIT: CHECK BOTH:
        # (1) Suffix bits Theorem 34: E[D(q_s)] <= 0!
        # (2) Each top bit k=0..K-1 Theorem 34: sum_{s,t} W_k(s,t) * (h(max(q_s, q_t)) - 0.5*(h(q_s)+h(q_t))) <= 0!
        # (3) Jaw 1 (indep union on suffix): sum_{s,t} lam_s lam_t h(q_s + q_t - q_s q_t) <= H_bot!
        viol = torch.zeros(B, dtype=torch.float64)
        # Jaw 1:
        x = q.unsqueeze(2); y = q.unsqueeze(1)
        W_ind = lam.unsqueeze(2) * lam.unsqueeze(1)
        viol = viol + torch.relu((W_ind * h_t(x + y - x * y)).sum(dim=(1, 2)) - H_bot)
        # Suffix Theorem 34 (for each suffix bit, splitting a suffix bit has NO downstream effect since suffix bits are iid given leaf s!):
        # Wait: let's check BOTH with and without suffix E[D(q)] <= 0!
        # Actually, on the 2-level tree, suffix bits ARE independent given s, so Delta_{suffix} = E[D(q)] <= 0 EXACTLY!
        # Wait: in Checkpoint 14's test_cp14_thm33_asymptotic_tree.py, it summed Delta_0 + ... + Delta_{K-1} + Delta_{suffix} <= 0!
        # Here we enforce EACH Delta_k <= 0 separately!
        E_Dq = (lam * D_t(q)).sum(dim=1)
        viol = viol + torch.relu(E_Dq)

        # Top bits k = 0..K-1:
        g_mat = h_t(torch.maximum(x, y)) - 0.5 * (hq.unsqueeze(2) + hq.unsqueeze(1))
        for k in range(K):
            m = 1 << k
            # Start at prefix length k+1 with (pr, pr | (1<<k)) weight = pref_p[k][pr] * xk * (1-xk)
            w_init = pref_p[k] * cond_p[k] * (1.0 - cond_p[k])  # (B, m)
            J = torch.zeros((B, 2 * m, 2 * m), dtype=torch.float64)
            idx = torch.arange(m)
            J[:, idx, m + idx] = w_init
            J[:, m + idx, idx] = w_init
            for i in range(k + 1, K):
                xi = cond_p[i].unsqueeze(2); yi = cond_p[i].unsqueeze(1)
                p11 = torch.minimum(xi, yi)
                p00 = 1.0 - torch.maximum(xi, yi)
                p10 = torch.relu(xi - yi)
                p01 = torch.relu(yi - xi)
                row0 = torch.cat([J * p00, J * p01], dim=2)
                row1 = torch.cat([J * p10, J * p11], dim=2)
                J = torch.cat([row0, row1], dim=1)
            delta_k = (J * g_mat).sum(dim=(1, 2))
            viol = viol + torch.relu(delta_k)

        loss = (obj_p + 60.0 * viol + 5.0 * torch.relu(0.05 - H_bot)).sum()
        loss.backward(); opt.step()
        if step % 200 == 199:
            with torch.no_grad():
                ok = (viol < 1e-5) & (H_bot > 0.05)
                if ok.any():
                    cand = torch.where(ok, obj_p, torch.full_like(obj_p, 9.0))
                    bi = int(torch.argmin(cand).item())
                    if cand[bi].item() < best_p:
                        best_p = cand[bi].item()
                        wit = (p_bot[bi].item(), p_top_max[bi].item(), H_bot[bi].item())
    print(f"  K={K}: min max(top, bot) = {best_p:.6f} (bot={wit[0]:.5f}, top={wit[1]:.5f}, H={wit[2]:.4f})", flush=True)
