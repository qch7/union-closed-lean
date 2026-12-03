import math, numpy as np

def h_np(x):
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc))

# Test 1: Eigenvalues of K(x, y) = h(x + y - xy) on [0, 1]!
N = 200
g = np.linspace(1e-4, 1.0 - 1e-4, N)
X, Y = np.meshgrid(g, g, indexing='ij')
K = h_np(X + Y - X * Y)
eigs = np.linalg.eigvalsh(K)
print(f"K(x,y) = h(x+y-xy) on {N} pts:")
print(f"  5 smallest eigs: {eigs[:5]}")
print(f"  5 largest  eigs: {eigs[-5:]}")

# Also test K_bopp(x, y) = h(x+y-xy) - c * 0.5 * ((1-y)h(x) + (1-x)h(y))!!
c0 = (3.0 - math.sqrt(5.0)) / 2.0
K_bopp = K - (1.0 / (1.0 - c0)) * 0.5 * ((1.0 - Y) * h_np(X) + (1.0 - X) * h_np(Y))
eigs_b = np.linalg.eigvalsh(K_bopp)
print(f"K_bopp(x,y) = h(x+y-xy) - phi/2*((1-y)h(x)+(1-x)h(y)):")
print(f"  5 smallest eigs: {eigs_b[:5]}")
print(f"  5 largest  eigs: {eigs_b[-5:]}")

# Also test K_r(x, y) = h(r_theta(x, y)) for theta = 0.02381!
th = 0.02381
K_th = h_np(th * np.maximum(X, Y) + (1.0 - th) * (X + Y - X * Y))
eigs_th = np.linalg.eigvalsh(K_th)
print(f"K_th(x,y) = h(r_0.02381(x,y)):")
print(f"  5 smallest eigs: {eigs_th[:5]}")
print(f"  5 largest  eigs: {eigs_th[-5:]}")

# Also test K_opt(x, y) = h(r*(x, y))!
K_opt = h_np(np.clip(0.5, np.maximum(X, Y), np.minimum(1.0, X + Y)))
eigs_opt = np.linalg.eigvalsh(K_opt)
print(f"K_opt(x,y) = h(r*(x,y)):")
print(f"  5 smallest eigs: {eigs_opt[:5]}")
print(f"  5 largest  eigs: {eigs_opt[-5:]}")
