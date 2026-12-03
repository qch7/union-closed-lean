import math
import numpy as np

def h(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

def D(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return x * (1.0 - x) * math.log2((1.0 - x) / x)

# 1. Exact 2-level UNIFORM tree: root p0 in (0, 0.5), leaf densities q0, q1 in (0, 1).
# Uniformity: p0 / (1 - p0) = 2^{m * (h(q1) - h(q0))} => m = log2((1-p0)/p0) / (h(q0) - h(q1)) (requires h(q0) > h(q1) when p0 < 0.5!)
# Wait: as m -> inf, p0 -> 0 unless h(q0) - h(q1) = c / m!
# So for ANY (p0, q0, q1) with h(q0) > h(q1), m = log2((1-p0)/p0) / (h(q0) - h(q1)) is EXACTLY DETERMINED!
# Let's check BOTH:
#   Delta_0 = D(p0) + p0*(1-p0) * m * (h(max(q0, q1)) - (h(q0)+h(q1))/2) * 2
#   Wait! Plug m = log2((1-p0)/p0) / (h(q0) - h(q1)) into Delta_0!!
#   HOLD EVERYTHING!! LOOK AT WHAT CANCELS!!
#   D(p0) = p0*(1-p0) * log2((1-p0)/p0)!!
#   AND m * (h(q1) - h(q0)) = -log2((1-p0)/p0)!!
#   IF q1 > q0 (AND h(q0) > h(q1), i.e., q1 > 1 - q0!!):
#     h(max(q0, q1)) - (h(q0)+h(q1))/2 = (h(q1) - h(q0)) / 2!!
#     SO 2 * p0*(1-p0) * m * (h(q1) - h(q0)) / 2 = -p0*(1-p0) * log2((1-p0)/p0) = -D(p0)!!
#   THEREFORE Delta_0 == 0 IDENTICALLY FOR EVERY UNIFORM 2-LEVEL TREE WITH q1 > 1 - q0!!
print("=== Exact 2-level UNIFORM tree check ===")
best_p_sum = 1.0
best_info_sum = None
for p0 in np.linspace(0.01, 0.499, 100):
    for q0 in np.linspace(0.01, 0.499, 100):
        for q1 in np.linspace(1.0 - q0 + 0.002, 0.999, 100):
            p_leaf = (1.0 - p0) * q0 + p0 * q1
            p_max = max(p0, p_leaf)
            if p_max >= best_p_sum:
                continue
            # Check sum_i Delta_i = m * ((1-p0)*D(q0) + p0*D(q1))
            # Since Delta_0 = 0 identically!!
            leaf_D = (1.0 - p0) * D(q0) + p0 * D(q1)
            if leaf_D <= 0.0:
                best_p_sum = p_max
                m = math.log2((1-p0)/p0) / (h(q0) - h(q1))
                best_info_sum = (p_max, p0, q0, q1, p_leaf, m, leaf_D)

print("Min p_max on uniform 2-level tree with Delta_0 <= 0 AND sum Delta_i <= 0:")
if best_info_sum:
    p_max, p0, q0, q1, p_leaf, m, leaf_D = best_info_sum
    print(f"  p_max = {p_max:.6f} (p0={p0:.4f}, p_leaf={p_leaf:.4f}, q0={q0:.4f}, q1={q1:.4f}, m={m:.2f}, leaf_D={leaf_D:+.6f})")
else:
    print("  NONE < 0.5!!")

# WAIT A SECOND!! CHECK WHAT JUST HAPPENED!!
# On a 2-level uniform tree with q1 > 1 - q0:
#   Delta_0 == 0 IDENTICALLY!
#   Delta_i == (1-p0)*D(q0) + p0*D(q1) for every leaf i!
#   So Theorem 34 (ALL k) holds IFF (1-p0)*D(q0) + p0*D(q1) <= 0!!
#   AND WHAT IS min { max(p0, (1-p0)*q0 + p0*q1) : (1-p0)*D(q0) + p0*D(q1) <= 0 }?!
#   Check the result right above!!
