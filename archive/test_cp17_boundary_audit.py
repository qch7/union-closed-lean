import math
import numpy as np

def h(x):
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

def h_np(x):
    xc = np.clip(x, 1e-300, 1.0 - 1e-16)
    res = -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc))
    res = np.where((x <= 0.0) | (x >= 1.0), 0.0, res)
    return res

def ratio_val(x, y, th):
    u = 1.0 - x
    v = 1.0 - y
    num = v * h(x) + u * h(y) - h(1.0 - u * v)
    r = th * max(x, y) + (1.0 - th) * (1.0 - u * v)
    den = h(r)
    if den <= 0.0:
        return 0.0
    return num / den

# Check ALL boundaries for theta = 0.105!
th = 0.105
print("=== Boundary audit for theta =", th, "===")

# 1. x -> 0, y -> 0 (various angles y = k*x)
print("\n1. Near (0, 0):")
for eps in [1e-2, 1e-4, 1e-6, 1e-8, 1e-10]:
    vals = [ratio_val(eps, k * eps, th) for k in [0.1, 0.5, 1.0, 2.0, 10.0]]
    print(f"  eps={eps:.0e}: max={max(vals):.10f}  vals={[round(v, 8) for v in vals]}")

# 2. x -> 0, y fixed
print("\n2. Near (0, y):")
for y in [0.05, 0.2, 0.38, 0.5, 0.8, 0.99]:
    vals = [ratio_val(eps, y, th) for eps in [1e-2, 1e-4, 1e-6, 1e-8, 1e-12]]
    print(f"  y={y:.2f}: vals={[round(v, 8) for v in vals]}")

# 3. x -> 1, y fixed (note: r -> 1, h(r) -> 0!! CHECK THIS CAREFULLY!!)
print("\n3. Near (1, y) [CRITICAL: r -> 1, h(r) -> 0!!]:")
for y in [0.01, 0.1, 0.3, 0.5, 0.8, 0.99]:
    vals = [ratio_val(1.0 - eps, y, th) for eps in [1e-2, 1e-4, 1e-6, 1e-8, 1e-12]]
    print(f"  y={y:.2f}: vals={[round(v, 8) for v in vals]}")

# 4. x -> 1, y -> 1 (u, v -> 0) [CRITICAL!!]
print("\n4. Near (1, 1) [CRITICAL: u, v -> 0!!]:")
for eps in [1e-2, 1e-4, 1e-6, 1e-8, 1e-10]:
    vals = [ratio_val(1.0 - eps, 1.0 - k * eps, th) for k in [0.1, 0.5, 1.0, 2.0, 10.0]]
    print(f"  u={eps:.0e}: max={max(vals):.10f}  vals={[round(v, 8) for v in vals]}")
