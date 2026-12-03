import math
import numpy as np

def h_np(x):
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc))

# 1. Verify exact algebraic identity:
# (ln 2) h(1 - u v) = u(1 - ln u) * v(1 - ln v) - (u ln u)(v ln v) - sum_{m>=2} (u v)^m / (m(m-1))
u = np.linspace(1e-4, 1.0 - 1e-4, 50)
U, V = np.meshgrid(u, u, indexing='ij')
lhs = math.log(2.0) * h_np(1.0 - U * V)
term1 = (U * (1.0 - np.log(U))) * (V * (1.0 - np.log(V)))
term2 = -(U * np.log(U)) * (V * np.log(V))
# sum_{m>=2} z^m / (m(m-1)) = z + (1-z) ln(1-z)
Z = U * V
term3 = -(Z + (1.0 - Z) * np.log(1.0 - Z))
print("Max identity error:", np.max(np.abs(lhs - (term1 + term2 + term3))))

# 2. Check the exact spectrum of K_c(x,y) = h(x+y-xy) - (c/2)*((1-y)h(x) + (1-x)h(y))
# and also check the spectrum of delta_plus(x,y) = min(x,y)-xy and delta_minus(x,y) = max(0,x+y-1)-xy!
N = 200
g = np.linspace(1e-4, 1.0 - 1e-4, N)
X, Y = np.meshgrid(g, g, indexing='ij')
K = h_np(X + Y - X * Y)
B = 0.5 * ((1.0 - Y) * h_np(X) + (1.0 - X) * h_np(Y))

for c in [0.0, 1.0, 1.5, (1+math.sqrt(5))/2, 1.65, 1.7, 2.0]:
    Kc = K - c * B
    eigs = np.linalg.eigvalsh(Kc)
    n_pos = int(np.sum(eigs > 1e-10))
    print(f"c={c:.6f}: n_pos={n_pos}, top3={eigs[-3:][::-1]}, min={eigs[0]:.4f}, min_entry={Kc.min():.6f}")

# 3. Spectrum of delta_plus and delta_minus!
dp = np.minimum(X, Y) - X * Y
dm = np.maximum(0.0, X + Y - 1.0) - X * Y
ep = np.linalg.eigvalsh(dp)
em = np.linalg.eigvalsh(dm)
print(f"\ndelta_plus  eigs: min={ep[0]:.6e}, max={ep[-1]:.6f}, n_neg={np.sum(ep < -1e-12)}")
print(f"delta_minus eigs: min={em[0]:.6f}, max={em[-1]:.6f}, n_pos={np.sum(em > 1e-12)}, n_neg={np.sum(em < -1e-12)}")

# 4. WAIT: What about K(x, y) restricted to [0, x_max]^2?
# Earlier we noticed u(1 - 2 ln u) is decreasing on x in [0, 0.3935].
# What are the eigenvalues of K on zero-mean vectors (i.e. P K P where P = I - 11^T/N)?
# Better: test conditionally negative definite (CND): v^T K v <= 0 for all v with sum(v)=0?
P = np.eye(N) - np.ones((N, N)) / N
for name, M in [("K(x+y-xy)", K), ("K_bopp", K - ((1+math.sqrt(5))/2) * B)]:
    PM = P @ M @ P
    e_pm = np.linalg.eigvalsh(PM)
    print(f"\nZero-sum projected {name}: top3={e_pm[-3:][::-1]}, bot3={e_pm[:3]}")
    for xmax in [0.39, 0.50, 0.60, 0.70, 0.80, 1.0]:
        idx = g <= xmax
        sub = M[np.ix_(idx, idx)]
        m = sub.shape[0]
        Ps = np.eye(m) - np.ones((m, m)) / m
        es = np.linalg.eigvalsh(Ps @ sub @ Ps)
        print(f"  on [0, {xmax:.2f}] (m={m}): max_zero_sum_eig = {es[-1]:+.6e}, min = {es[0]:+.6e}")
