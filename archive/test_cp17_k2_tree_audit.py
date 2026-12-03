import math
import numpy as np

def h(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

def D(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return x * (1.0 - x) * math.log2((1.0 - x) / x)

# Test K=2 root bits (4 branches s in {00, 01, 10, 11}) + m i.i.d. leaf bits with densities q_s!
# Uniformity: prob w_s of branch s satisfies w_s = 2^{m * h(q_s)} / Z (exact asymptotic uniform subset!)
# Let's parametrize directly by (m, q00, q01, q10, q11) in (0, 1)^4!
#Wait: for m large, h(q_s) must differ by O(1/m) for w_s to be non-degenerate!
# Even better: parametrize by ANY positive weights w00, w01, w10, w11 (sum=1) and densities q00, q01, q10, q11
# and check if there exists m > 0 such that log2(w_s / w_00) = m * (h(q_s) - h(q_00))!
# Simplest exact parametrization: choose m > 0 and q00, q01, q10, q11 in (0, 1):
#   log2(w_s) = m * h(q_s) - const => w_s = 2^{m * h(q_s)} / sum_t 2^{m * h(q_t)}!
# Wait: what if some branch has 0 sets (w_s = 0)? We can include a mask of active branches (size 2, 3, or 4)!

def eval_K2_tree(m, qs, active=(1,1,1,1)):
    # Root bits: bit 0 (first), bit 1 (second). State index s = b0 + 2*b1 in {0,1,2,3}
    #Wait: let bit 0 be high-level split: s in {00, 01} has b0=0, s in {10, 11} has b0=1.
    # Let's index s = 2*b0 + b1: 0=(0,0), 1=(0,1), 2=(1,0), 3=(1,1).
    hs = [h(q) for q in qs]
    max_mh = max(m * hs[s] for s in range(4) if active[s])
    unnorm = [active[s] * (2.0 ** (m * hs[s] - max_mh)) for s in range(4)]
    Z = sum(unnorm)
    w = [u / Z for u in unnorm]

    p0 = w[2] + w[3]
    p1 = w[1] + w[3]
    p_leaf = sum(w[s] * qs[s] for s in range(4))
    p_max = max(p0, p1, p_leaf)

    # Conditional probs at bit 1 given bit 0:
    w0 = w[0] + w[1]
    w1 = w[2] + w[3]
    x1_0 = w[1] / w0 if w0 > 0 else 0.0
    x1_1 = w[3] / w1 if w1 > 0 else 0.0

    # Delta_leaf (each of the m leaves):
    delta_leaf_one = sum(w[s] * D(qs[s]) for s in range(4))
    sum_delta_leaves = m * delta_leaf_one

    # Delta_1 (bit 1):
    delta_1 = 0.0
    if 0 < x1_0 < 1:
        delta_1 += w0 * (D(x1_0) + 2.0 * x1_0 * (1.0 - x1_0) * m * (h(max(qs[0], qs[1])) - 0.5*(hs[0]+hs[1])))
    if 0 < x1_1 < 1:
        delta_1 += w1 * (D(x1_1) + 2.0 * x1_1 * (1.0 - x1_1) * m * (h(max(qs[2], qs[3])) - 0.5*(hs[2]+hs[3])))

    # Delta_0 (bit 0):
    delta_0 = 0.0
    if 0 < p0 < 1:
        # At bit 1, comonotonic coupling of x1_0 and x1_1:
        c1 = h(max(x1_0, x1_1)) - 0.5 * (h(x1_0) + h(x1_1))
        # Transitions at bit 1:
        p00 = 1.0 - max(x1_0, x1_1) # pairs (00, 10) -> states (0, 2)
        p11 = min(x1_0, x1_1)       # pairs (01, 11) -> states (1, 3)
        p10 = max(0.0, x1_0 - x1_1) # pairs (01, 10) -> states (1, 2)
        p01 = max(0.0, x1_1 - x1_0) # pairs (00, 11) -> states (0, 3)
        c_leaf = (
            p00 * (h(max(qs[0], qs[2])) - 0.5*(hs[0]+hs[2])) +
            p11 * (h(max(qs[1], qs[3])) - 0.5*(hs[1]+hs[3])) +
            p10 * (h(max(qs[1], qs[2])) - 0.5*(hs[1]+hs[2])) +
            p01 * (h(max(qs[0], qs[3])) - 0.5*(hs[0]+hs[3]))
        )
        delta_0 = D(p0) + 2.0 * p0 * (1.0 - p0) * (c1 + m * c_leaf)

    return p_max, (p0, p1, p_leaf), (delta_0, delta_1, delta_leaf_one, delta_0 + delta_1 + sum_delta_leaves)

# Random + local search over K=2 uniform trees!
rng = np.random.default_rng(42)
best_max = (1.0, None)
best_sum = (1.0, None)
for act in [(1,1,1,1), (1,1,1,0), (1,1,0,1), (1,0,1,1), (0,1,1,1)]:
    for _ in range(150000):
        m = 10.0 ** rng.uniform(0.0, 3.0)
        qs = rng.uniform(0.01, 0.99, 4)
        pm, ps, ds = eval_K2_tree(m, qs, act)
        if pm < 0.5:
            d0, d1, dl, dsum = ds
            if max(d0, d1, dl) <= 1e-12 and pm < best_max[0]:
                best_max = (pm, (act, m, qs, ps, ds))
            if dsum <= 1e-12 and pm < best_sum[0]:
                best_sum = (pm, (act, m, qs, ps, ds))

print("=== K=2 Uniform Tree Audit (750,000 samples) ===")
print("Best (min p_max) surviving max_k Delta_k <= 0:", best_max[0])
if best_max[1]:
    act, m, qs, ps, ds = best_max[1]
    print(f"  act={act}, m={m:.2f}, qs={np.round(qs,4)}, ps={np.round(ps,4)}, ds={[round(x,5) for x in ds]}")
print("Best (min p_max) surviving sum_k Delta_k <= 0:", best_sum[0])
if best_sum[1]:
    act, m, qs, ps, ds = best_sum[1]
    print(f"  act={act}, m={m:.2f}, qs={np.round(qs,4)}, ps={np.round(ps,4)}, ds={[round(x,5) for x in ds]}")
