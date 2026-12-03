import math, numpy as np
from scipy.optimize import brentq

def h_bin(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)

def diff(p):
    lhs = 1.0 - h_bin(p)
    rhs = (h_bin(p) - h_bin(2*p - p*p)) / (1.0 - 2*p)
    return lhs - rhs

p_star = brentq(diff, 0.382, 0.45)
print(f"Crossover p* where [1 - h(p)] == [h(p) - h(2p - p^2)] / (1 - 2p): p* = {p_star:.10f}")
for p in [0.383, 0.385, 0.387, 0.388, 0.389, 0.390]:
    lhs = 1.0 - h_bin(p)
    rhs = (h_bin(p) - h_bin(2*p - p*p)) / (1.0 - 2*p)
    print(f"  p={p:.4f}: 1-h(p)={lhs:.6f}, [h(p)-h(2p-p^2)]/(1-2p)={rhs:.6f}  {'PASS' if lhs > rhs else 'FAIL'}")
