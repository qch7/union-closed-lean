import math, itertools, numpy as np

def h(x):
    if x <= 1e-15 or x >= 1.0 - 1e-15: return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

def D(x):
    if x <= 1e-15 or x >= 1.0 - 1e-15: return 0.0
    return x * (1.0 - x) * math.log2((1.0 - x) / x)

def eval_full_thm24(elems, n):
    """Exact evaluation of Theorem 24 averaged over ALL pi in S_n, and best/worst pi."""
    N = len(elems)
    H = math.log2(N)
    # Compute D_KL(A U B || U) = H(U) - H(A U B)
    counts = {}
    for x in elems:
        for y in elems:
            u = x | y
            counts[u] = counts.get(u, 0) + 1
    tot = N * N
    H_AB = -sum((c / tot) * math.log2(c / tot) for c in counts.values())
    DKL = H - H_AB

    beta = 0.206054
    c_star = 0.5 * (1.0 - beta) # 0.396973

    D_vals = []; G_vals = []; B_vals = []
    # For n <= 5, enumerate all permutations (or sample if n > 5)
    perms = list(itertools.permutations(range(n)))
    for pi in perms:
        # Compute D_pi and sum_i H(A_i U B_i | A_<i, B_<i)
        D_pi = 0.0
        H_cond_AB = 0.0
        groups = [elems]
        for bit in pi:
            # 1. D_pi
            xs = []
            ws = []
            new_groups = []
            for g in groups:
                g0 = [x for x in g if not ((x >> bit) & 1)]
                g1 = [x for x in g if ((x >> bit) & 1)]
                x = len(g1) / len(g)
                w = len(g) / N
                xs.append(x); ws.append(w)
                if g0 and g1:
                    D_pi += w * D(x)
                if g0: new_groups.append(g0)
                if g1: new_groups.append(g1)
            # 2. E[h(X_i + Y_i - X_i Y_i)]
            for a in range(len(xs)):
                for b in range(len(xs)):
                    u = xs[a] + xs[b] - xs[a] * xs[b]
                    H_cond_AB += ws[a] * ws[b] * h(u)
            groups = new_groups
        G_pi = H_AB - H_cond_AB
        B_pi = c_star - 0.5 * beta * (D_pi / H) + (DKL + G_pi) / (2.0 * H)
        D_vals.append(D_pi / H); G_vals.append(G_pi / H); B_vals.append(B_pi)
    ps = [sum((x >> i) & 1 for x in elems) / N for i in range(n)]
    return max(ps), DKL/H, np.mean(D_vals), np.mean(G_vals), np.mean(B_vals), min(B_vals), max(B_vals)

def eval_thm30(elems, n, pi=None):
    """Exact evaluation of Theorem 30 (6-line Gibbs-tilted Boppana) + Donsker-Varadhan!"""
    N = len(elems)
    H = math.log2(N)
    if pi is None: pi = list(range(n))
    # Compute w_i = H(A_i | A_<i) along pi
    w = [0.0] * n
    groups = [elems]
    for bit in pi:
        new_groups = []
        for g in groups:
            g0 = [x for x in g if not ((x >> bit) & 1)]
            g1 = [x for x in g if ((x >> bit) & 1)]
            if g0 and g1:
                w[bit] += (len(g) / N) * h(len(g1) / len(g))
            if g0: new_groups.append(g0)
            if g1: new_groups.append(g1)
        groups = new_groups
    # W(x) = sum_i w_i x_i for each x in elems
    W = np.array([sum(w[i] for i in range(n) if (x >> i) & 1) for x in elems], dtype=np.float64)
    # m(tau) = E_{P_tau}[W] / H, where P_tau(x) propto 2^{-tau W(x)}
    c0 = (3.0 - math.sqrt(5.0)) / 2.0
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    # Compute exact m(0) and optimize tau in [0, 3] for Theorem 30 exact inequality:
    # 1 >= (phi/2)*(1 - m(tau)) + (phi/2)*(1 - p_max)*(1 - DKL(P_tau || U)/H)
    # Solve for p_max:
    # (phi/2)*(1 - p_max)*(H(P_tau)/H) <= 1 - (phi/2)*(1 - m(tau))
    # => 1 - p_max <= [2/phi - (1 - m(tau))] / (H(P_tau)/H)
    # => p_max >= 1 - [2/phi - 1 + m(tau)] / (H(P_tau)/H)
    best_lb = 0.0; best_tau = 0.0
    for tau in np.linspace(0.0, 2.5, 101):
        lw = -tau * W * math.log(2.0)
        lw -= np.max(lw)
        p_t = np.exp(lw); p_t /= np.sum(p_t)
        H_t = float(-np.sum(p_t[p_t > 1e-15] * np.log2(p_t[p_t > 1e-15])))
        m_t = float(np.sum(p_t * W)) / H
        if H_t > 1e-9:
            rhs = (2.0 / phi - 1.0 + m_t) / (H_t / H)
            lb = 1.0 - rhs
            if lb > best_lb:
                best_lb = lb; best_tau = tau
    # Also test Donsker-Varadhan lower bound on DKL(A U B || U) / H -> Jaw 1 bound:
    # p_max >= c0 + DKL_DV / (phi * H)
    # E[W(A U B)] / H = m(0) + sum_i w_i p_i (1 - p_i) / H
    ps = [sum((x >> i) & 1 for x in elems) / N for i in range(n)]
    EW_AB = sum(w[i] * (2.0 * ps[i] - ps[i]**2) for i in range(n)) / H
    best_dv = 0.0
    for th in np.linspace(0.0, 3.0, 121):
        lw = th * W * math.log(2.0)
        m_max = np.max(lw)
        Lam = (m_max + math.log(np.mean(np.exp(lw - m_max)))) / (math.log(2.0) * H)
        dv = th * EW_AB - Lam
        if dv > best_dv: best_dv = dv
    lb_dv = c0 + best_dv / phi
    return best_lb, best_tau, lb_dv, best_dv

# Generate ALL 3-bit UC families (|F| >= 2)
uc3 = []
for mask in range(1, 1 << 8):
    elems = [x for x in range(8) if (mask >> x) & 1]
    if len(elems) < 2: continue
    s = set(elems)
    if all((x | y) in s for x in elems for y in elems):
        uc3.append(elems)

print(f"=== ALL {len(uc3)} 3-BIT UC FAMILIES: FULL THEOREM 24 & THEOREM 30 ===", flush=True)
min_Bavg = 9.0; w_Bavg = None
min_Bmin = 9.0; w_Bmin = None
min_T30 = 9.0; w_T30 = None
min_comb = 9.0; w_comb = None
for F in uc3:
    mp, dkl, davg, gavg, bavg, bmin, bmax = eval_full_thm24(F, 3)
    t30, tau, lbdv, dv = eval_thm30(F, 3)
    if bavg < min_Bavg: min_Bavg = bavg; w_Bavg = (F, mp, bavg, davg, dkl, gavg)
    if bmin < min_Bmin: min_Bmin = bmin; w_Bmin = (F, mp, bmin, davg, dkl, gavg)
    if t30 < min_T30: min_T30 = t30; w_T30 = (F, mp, t30, tau, lbdv)
    if max(t30, lbdv) < min_comb: min_comb = max(t30, lbdv); w_comb = (F, mp, t30, lbdv)

print(f"  Min avg_pi Thm24 bound : {min_Bavg:.6f} at {w_Bavg}")
print(f"  Min worst_pi Thm24 bnd : {min_Bmin:.6f} at {w_Bmin}")
print(f"  Min Thm30 (Gibbs) bnd  : {min_T30:.6f} at {w_T30}")
print(f"  Min max(Thm30, DV) bnd : {min_comb:.6f} at {w_comb}")

# Now test classic 4-bit and 5-bit families + K-duplicate stress tests!
print("\n=== CLASSIC 4-BIT & 5-BIT UC FAMILIES + DUPLICATES ===", flush=True)
cases = [
    ("Cube {0,1}^4", list(range(16)), 4),
    ("Chain C_5 (4-bit)", [0, 1, 3, 7, 15], 4),
    ("A_3 (4-bit)", [0,1,2,3,4,5,6,7,15], 4),
    ("A_4 (5-bit)", list(range(16)) + [31], 5),
    ("K_{2,3} (5-bit)", [0,1,2,3] + [3|(b<<2) for b in range(1,8)], 5),
    ("F_1 ({0}xC_4 U {1}x({1}x{0,1}^2))", [0,1,3,7,12,13,14,15], 4),
    ("(0,2,7) dup x3 (5-bit)", [0, 0b00010, 0b11111], 5),
]
for name, F, n in cases:
    mp, dkl, davg, gavg, bavg, bmin, bmax = eval_full_thm24(F, n)
    t30, tau, lbdv, dv = eval_thm30(F, n)
    print(f"  {name:34s}: max_p={mp:.4f} | Thm24(avg={bavg:.5f}, min={bmin:.5f}) | Thm30={t30:.5f}(tau={tau:.2f}) | DV={lbdv:.5f}")
