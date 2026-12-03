import math, numpy as np

def h_np(x):
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc))

def a_adapt_np(x):
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    x0 = 1.0 - 1.0 / math.sqrt(2.0)
    m1 = (x > x0) & (x < 0.5)
    xm = x[m1]
    out[m1] = np.sqrt(np.clip((2.0 * xm - xm * xm - 0.5) / (xm * (1.0 - xm)), 0.0, 1.0))
    out[x >= 0.5] = 1.0
    return out

def r_adapt_np(x, y):
    ax = a_adapt_np(x); ay = a_adapt_np(y)
    return x + y - x * y - ax * ay * (np.minimum(x, y) - x * y)

g = np.linspace(1e-4, 1.0 - 1e-4, 600)
X, Y = np.meshgrid(g, g, indexing='ij')
denom = 0.5 * ((1.0 - Y) * h_np(X) + (1.0 - X) * h_np(Y))

for name, R in [
    ("ind2: x + y - xy (Boppana)", X + Y - X * Y),
    ("mix(theta=0.02381)", 0.02381 * np.maximum(X, Y) + (1.0 - 0.02381) * (X + Y - X * Y)),
    ("NEW Thm 40: a_adapt(x)", r_adapt_np(X, Y)),
    ("OPT: clip(0.5, max, min(1, x+y))", np.clip(0.5, np.maximum(X, Y), np.minimum(1.0, X + Y))),
]:
    rat = h_np(R) / denom
    idx = np.unravel_index(np.argmin(rat), rat.shape)
    min_rat = rat[idx]
    c_star = 1.0 - 1.0 / min_rat
    # Also check diagonal x == y!
    d_rat = np.diag(rat)
    di = int(np.argmin(d_rat))
    c_diag = 1.0 - 1.0 / d_rat[di]
    print(f"{name:34s} | diag c*={c_diag:.9f} (x={g[di]:.5f}) | ALL (x,y) c*={c_star:.9f} (x={X[idx]:.5f}, y={Y[idx]:.5f})")
