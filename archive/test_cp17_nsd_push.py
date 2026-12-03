import math
import numpy as np

def h_np(x):
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc))

N = 250
g = np.linspace(1e-4, 1.0 - 1e-4, N)
X, Y = np.meshgrid(g, g, indexing='ij')
K = h_np(X + Y - X * Y)
B = 0.5 * ((1.0 - Y) * h_np(X) + (1.0 - X) * h_np(Y))

print("=== 1. Exact threshold c_NSD for h(x+y-xy) - c*B(x,y) <= 0 ===")
for c in [1.80, 1.90, 1.95, 1.98, 1.99, 1.995, 1.999, 2.000]:
    Kc = K - c * B
    e_max = float(np.linalg.eigvalsh(Kc)[-1])
    print(f"  c={c:.4f}: max_eig = {e_max:+.6e}")

print("\n=== 2. Check if K_2 + a*h(x)h(y) + b*(1-x)(1-y) + d*x*y <= 0 ===")
# Notice: K_2 = K - 2*B <= 0.
# Check the generalized eigenvalues of M relative to (-K_2) using Cholesky/eig of -K_2!
negK2 = 2.0 * B - K
vals, vecs = np.linalg.eigh(negK2)
print(f"-K_2 min eig = {vals[0]:.3e}, max eig = {vals[-1]:.4f}")

# Test basis functions in RKHS of -K_2:
# For a vector v, v v^T <= t * (-K_2) iff v^T (-K_2)^+ v <= t!
# Let's compute ||v||^2_{RKHS} = sum_{eig > 1e-12} (u_k^T v)^2 / eig_k
mask = vals > 1e-12
inv_vals = np.where(mask, 1.0 / np.maximum(vals, 1e-30), 0.0)
def rkhs_norm_sq(v):
    proj = vecs.T @ v
    return float(np.sum((proj**2) * inv_vals))

for name, v in [
    ("1", np.ones(N)),
    ("x", g),
    ("1-x", 1.0 - g),
    ("x(1-x)", g * (1.0 - g)),
    ("h(x)", h_np(g)),
    ("(1-x)h(x)", (1.0 - g) * h_np(g)),
    ("x*h(x)", g * h_np(g)),
    ("(1-x)-(1-x)^2 = x(1-x)", g * (1.0 - g)),
    ("(1-x)-(1-x)^3", (1.0 - g) - (1.0 - g)**3),
]:
    nsq = rkhs_norm_sq(v)
    max_a = 1.0 / nsq if nsq > 0 else float('inf')
    # Verify numerically with eigvalsh(K_2 + 0.99*max_a * vv^T)
    e_chk = float(np.linalg.eigvalsh(K - 2.0 * B + 0.99 * max_a * np.outer(v, v))[-1])
    print(f"  v={name:22s}: rkhs_norm^2={nsq:12.4f}, max_a={max_a:.6f}, max_eig@0.99a={e_chk:+.3e}")

print("\n=== 3. Check K_2 + a*x(1-x)*y(1-y) and K_2 + a*h(x)*h(y) on bound c! ===")
# WAIT A SECOND!
# Look at v = x(1-x) = (1-x) - (1-x)^2 = f_2(x)!!
# We ALREADY KNOW -K_2(x, y) = (1/ln2) * [ f_2(x)f_2(y)/2 + f_3(x)f_3(y)/6 + ... ]!!
# So f_2(x)f_2(y) / (2 ln 2) <= -K_2(x, y) ANALYTICALLY!
# WAIT: What about h(x)h(y)? Check if max_a for h(x) stays bounded as N -> inf!
for NN in [50, 100, 200, 400]:
    gg = np.linspace(1e-4, 1.0 - 1e-4, NN)
    XX, YY = np.meshgrid(gg, gg, indexing='ij')
    nK2 = (1.0 - YY) * h_np(XX) + (1.0 - XX) * h_np(YY) - h_np(XX + YY - XX * YY)
    vv, uu = np.linalg.eigh(nK2)
    iv = np.where(vv > 1e-12, 1.0 / np.maximum(vv, 1e-30), 0.0)
    hv = h_np(gg)
    nsq_h = float(np.sum(((uu.T @ hv)**2) * iv))
    xv = gg * (1.0 - gg)
    nsq_x = float(np.sum(((uu.T @ xv)**2) * iv))
    print(f"  N={NN:3d}: max_a(h)={1.0/nsq_h:.6f}, max_a(x(1-x))={1.0/nsq_x:.6f} (theory 1/(2ln2)={1/(2*math.log(2)):.6f})")
