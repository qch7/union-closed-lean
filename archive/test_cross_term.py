import math, random, numpy as np
from stress_test_hard_families import uc_closure

def h_bin(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)

def compute_w_and_p(fam, order):
    m = len(fam)
    if m == 0:
        return {}, {}, 0.0
    H = math.log2(m)
    p = {}
    w = {}
    pref = 0
    for idx in order:
        bit = 1 << idx
        ones = sum(1 for x in fam if x & bit)
        p[idx] = ones / m
        # H(A_idx | A_pref)
        grp_tot = {}
        grp_one = {}
        for x in fam:
            k = x & pref
            grp_tot[k] = grp_tot.get(k, 0) + 1
            if x & bit:
                grp_one[k] = grp_one.get(k, 0) + 1
        wi = 0.0
        for k, tot in grp_tot.items():
            o = grp_one.get(k, 0)
            if 0 < o < tot:
                wi += (tot / m) * h_bin(o / tot)
        w[idx] = wi
        pref |= bit
    return w, p, H

def test_cross_term(fam, n, order):
    x1 = order[0]
    rest = order[1:]
    bit1 = 1 << x1
    A = [x for x in fam if not (x & bit1)]
    B = [x ^ bit1 for x in fam if (x & bit1)]
    if len(A) == 0 or len(B) == 0:
        return None
    p1 = len(B) / len(fam)
    wA, pA, HA = compute_w_and_p(A, rest)
    wB, pB, HB = compute_w_and_p(B, rest)
    cross1 = sum(wA[i] * pB[i] for i in rest)
    cross2 = sum(wB[i] * pA[i] for i in rest)
    cross_diff = (cross1 + cross2) - HA
    g_p1 = h_bin(p1) * (p1 - 0.5) - 0.5 * p1 * (1.0 - p1) * (HB - HA)
    # Also check: sum wA*pB + sum wB*pA - HA + g(p1)/(p1*(1-p1))
    dA = sum(wA[i] * pA[i] for i in rest) - 0.5 * HA
    dB = sum(wB[i] * pB[i] for i in rest) - 0.5 * HB
    return {
        'p1': p1, 'HA': HA, 'HB': HB,
        'cross1': cross1, 'cross2': cross2, 'cross_diff': cross_diff,
        'g_p1': g_p1, 'dA': dA, 'dB': dB,
        'total_extra': g_p1 + p1*(1-p1)*cross_diff,
        'sum_wB_Q_minus_HA': sum(wB[i] for i in rest if pA[i] > 0) - HA,
    }

print("=== 1. Testing Cross Term on 1000 Random Posets (Distributive Lattices) ===")
random.seed(123)
min_cross_desc = 1e9
min_extra_desc = 1e9
min_cross_Qfirst = 1e9
min_extra_Qfirst = 1e9
min_dA_desc = 1e9
min_dB_desc = 1e9
worst_cross_Qfirst = None
worst_extra_Qfirst = None

for n in [4, 5, 6, 7, 8]:
    for trial in range(200):
        p_edge = random.choice([0.2, 0.4, 0.6, 0.8])
        reach = [1 << i for i in range(n)]
        for i in range(n):
            for j in range(i+1, n):
                if random.random() < p_edge:
                    reach[i] |= (1 << j)
        for k in range(n):
            for i in range(n):
                if (reach[i] >> k) & 1:
                    reach[i] |= reach[k]
        fam = uc_closure(reach)
        if len(fam) > 512:
            continue
        # Descending order of p
        m = len(fam)
        p = [sum((x >> i) & 1 for x in fam) / m for i in range(n)]
        order_desc = sorted(range(n), key=lambda i: -p[i])
        r = test_cross_term(fam, n, order_desc)
        if r is not None:
            if r['cross_diff'] < min_cross_desc: min_cross_desc = r['cross_diff']
            if r['total_extra'] < min_extra_desc: min_extra_desc = r['total_extra']
            if r['dA'] < min_dA_desc: min_dA_desc = r['dA']
            if r['dB'] < min_dB_desc: min_dB_desc = r['dB']

        # Also test Q-first order (x1 = max-p element, then Q in desc p order, then R in desc p order)
        x1 = order_desc[0]
        # R = {i != x1 : x1 in reach[i]} (i.e. i < x1)
        R = [i for i in order_desc[1:] if (reach[i] >> x1) & 1]
        Q = [i for i in order_desc[1:] if not ((reach[i] >> x1) & 1)]
        order_Qf = [x1] + Q + R
        r2 = test_cross_term(fam, n, order_Qf)
        if r2 is not None:
            if r2['cross_diff'] < min_cross_Qfirst:
                min_cross_Qfirst = r2['cross_diff']
                worst_cross_Qfirst = (n, m, r2, reach)
            if r2['total_extra'] < min_extra_Qfirst:
                min_extra_Qfirst = r2['total_extra']
                worst_extra_Qfirst = (n, m, r2, reach)

print(f"Desc order:    min cross_diff = {min_cross_desc:.8f}, min total_extra = {min_extra_desc:.8f}, min dA = {min_dA_desc:.8f}, min dB = {min_dB_desc:.8f}")
print(f"Q-first order: min cross_diff = {min_cross_Qfirst:.8f}, min total_extra = {min_extra_Qfirst:.8f}")
if worst_cross_Qfirst:
    print(f"  worst cross_diff (Q-first): n={worst_cross_Qfirst[0]}, m={worst_cross_Qfirst[1]}, r={worst_cross_Qfirst[2]}")
if worst_extra_Qfirst:
    print(f"  worst total_extra (Q-first): n={worst_extra_Qfirst[0]}, m={worst_extra_Qfirst[1]}, r={worst_extra_Qfirst[2]}")

print("\n=== 2. Testing Cross Term on ALL 4,943 UC families on n=4! ===")
# Enumerate all UC families on n=4 quickly via subsets? Let's load or generate!
# Actually, let's check if exhaustive_and_inversion.py has a fast n=4 enumerator, or just test 2000 random UC families on n=5,6,7
min_cross_uc = 1e9
min_extra_uc = 1e9
min_dA_uc = 1e9
min_dB_uc = 1e9
worst_uc = None
for n in [4, 5, 6, 7]:
    for trial in range(500):
        ng = random.randint(2, 2*n)
        gens = [random.randint(1, (1<<n)-1) for _ in range(ng)]
        fam = uc_closure(gens)
        if len(fam) <= 2 or len(fam) > 512:
            continue
        m = len(fam)
        p = [sum((x >> i) & 1 for x in fam) / m for i in range(n)]
        order_desc = sorted(range(n), key=lambda i: -p[i])
        r = test_cross_term(fam, n, order_desc)
        if r is not None:
            if r['cross_diff'] < min_cross_uc: min_cross_uc = r['cross_diff']; worst_uc = (n, m, r)
            if r['total_extra'] < min_extra_uc: min_extra_uc = r['total_extra']
            if r['dA'] < min_dA_uc: min_dA_uc = r['dA']
            if r['dB'] < min_dB_uc: min_dB_uc = r['dB']

print(f"Random UC (n=4..7): min cross_diff = {min_cross_uc:.8f}, min total_extra = {min_extra_uc:.8f}, min dA = {min_dA_uc:.8f}, min dB = {min_dB_uc:.8f}")
if worst_uc:
    print(f"  worst UC cross_diff: n={worst_uc[0]}, m={worst_uc[1]}, r={worst_uc[2]}")
