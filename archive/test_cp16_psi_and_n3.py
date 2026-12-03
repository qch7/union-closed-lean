import math, numpy as np

def h_np(x):
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc))

def D_np(x):
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return xc * (1.0 - xc) * np.log2((1.0 - xc) / xc)

def Phi_x(x):
    # D(x) / (0.5 - x) = Phi(h(x))
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    near = np.abs(x - 0.5) < 1e-6
    out[near] = 1.0 / math.log(2.0)
    xm = x[~near]
    out[~near] = D_np(xm) / (0.5 - xm)
    return out

# Check Psi(x, y) = (y - x)*(Phi(y) - Phi(x)) - c * sgn(y - x)*(h(y) - h(x))
# Wait: remember from Theorem 33:
#   D_pi <= sum_{k<i} E[ X_k(1-X_k) * ( -sgn(Y-X)*(h(Y) - h(X)) ) ]
# And from (**):
#   sum_k (0.5 - p_k) E[Phi(X_k)] = D_pi + sum_i Cov(X_i, Phi(X_i))
# Wait: AT i = k+1 (no intermediate steps!), for each node a:
#   Cov_k(X_i, Phi(X_i)) = X_k(1-X_k) * (Y - X) * (Phi(Y) - Phi(X))!
# Notice that if we put weight 1 on Theorem 33:
#   D_pi + Cov = sum X_k(1-X_k) * [ (Y - X)*(Phi(Y) - Phi(X)) - sgn(Y - X)*(h(Y) - h(X)) ]!
# Wait: what if we check the sign of Psi(x, y) in the two regions x+y <= 1 vs x+y > 1?
g = np.linspace(1e-4, 1.0 - 1e-4, 500)
X, Y = np.meshgrid(g, g, indexing='ij')
mask_lt = (X < Y)
dx = Y - X
dPhi = Phi_x(Y) - Phi_x(X)
dh = h_np(Y) - h_np(X)

# Check ratio (dx * dPhi) / dh when X < Y and X + Y < 1 (so dh > 0, dPhi > 0)!
reg1 = mask_lt & (X + Y < 0.999)
rat1 = np.where(reg1, (dx * dPhi) / np.maximum(dh, 1e-12), -99.0)
idx1 = np.unravel_index(np.argmax(rat1), rat1.shape)
print(f"Region 1 (x < y, x+y < 1): max (y-x)(Phi(y)-Phi(x)) / (h(y)-h(x)) = {rat1[idx1]:.6f} at x={X[idx1]:.4f}, y={Y[idx1]:.4f}")

# Check ratio (dx * dPhi) / dh when X < Y and X + Y > 1 (so dh < 0, dPhi < 0)!
reg2 = mask_lt & (X + Y > 1.001)
rat2 = np.where(reg2, (dx * dPhi) / np.minimum(dh, -1e-12), 99.0)
idx2 = np.unravel_index(np.argmin(rat2), rat2.shape)
print(f"Region 2 (x < y, x+y > 1): min (y-x)(Phi(y)-Phi(x)) / (h(y)-h(x)) = {rat2[idx2]:.6f} at x={X[idx2]:.4f}, y={Y[idx2]:.4f}")

# ALSO CHECK: What is the EXACT ratio on ALL 2-step (n=3) UC families of:
#   LHS = sum_k (0.5 - p_k) E[Phi(X_k)]
#   vs D_pi
#   vs sum_i Cov(X_i, Phi(X_i))
#   vs Theorem 33's bound -down(pi)!!
print("\n=== CHECKING (**), D_pi, Cov, AND THM 33 ON 3-BIT SEPARATING UC FAMILIES ===")
def is_uc(F):
    S = set(F)
    return all((a | b) in S for a in F for b in F)

# Also check on our worst 3-bit non-UC uniform families that VIOLATE Thm 34!
# Wait: earlier we found ZERO 3-bit uniform families with p_max < 0.5 survive Thm 34!
# Let's see HOW the 3-bit uniform subsets with p_max < 0.5 violate Thm 34 (which Delta_k > 0? Delta_0, Delta_1, or Delta_2?)!
viol_by = [0, 0, 0]
tot_lt = 0
for mask in range(1, 1 << 8):
    F = [x for x in range(8) if (mask >> x) & 1]
    if len(F) < 2: continue
    ps = [sum((x >> b) & 1 for x in F) / len(F) for b in range(3)]
    if max(ps) >= 0.5 - 1e-12: continue
    tot_lt += 1
    # Compute Delta_0, Delta_1, Delta_2 along perm (0, 1, 2)
    probs = np.zeros(8); 
    for x in F: probs[x] = 1.0 / len(F)
    cond_p = []; marg_p = []
    for i in range(3):
        m = 1 << i
        arr = probs.reshape(1 << (2 - i), 2, m).sum(axis=0)
        tot = arr[0] + arr[1]
        cp = np.where(tot > 0, arr[1] / np.where(tot > 0, tot, 1.0), 0.0)
        cond_p.append(cp); marg_p.append(tot)
    deltas = []
    for k in range(3):
        dk = float(np.sum(marg_p[k] * np.array([D_np(x) if 0<x<1 else 0.0 for x in cond_p[k]])))
        # downstream
        m = 1 << k
        w_init = marg_p[k] * cond_p[k] * (1.0 - cond_p[k])
        J = np.zeros((2 * m, 2 * m))
        for a in range(m):
            J[a, m + a] = w_init[a]
            J[m + a, a] = w_init[a]
        for i in range(k + 1, 3):
            cp = cond_p[i]
            X = cp[:, None]; Y = cp[None, :]
            hi = np.array([h_np(x) if 0<x<1 else 0.0 for x in cp])
            gmat = np.vectorize(lambda t: h_np(t) if 0<t<1 else 0.0)(np.maximum(X, Y)) - 0.5 * (hi[:, None] + hi[None, :])
            dk += float(np.sum(J * gmat))
            # advance comonotonically
            p11 = np.minimum(X, Y); p00 = 1.0 - np.maximum(X, Y)
            p10 = np.maximum(0.0, X - Y); p01 = np.maximum(0.0, Y - X)
            mi = 1 << i
            Jn = np.zeros((2 * mi, 2 * mi))
            Jn[:mi, :mi] = J * p00; Jn[:mi, mi:] = J * p01
            Jn[mi:, :mi] = J * p10; Jn[mi:, mi:] = J * p11
            J = Jn
        deltas.append(dk)
    for k in range(3):
        if deltas[k] > 1e-10: viol_by[k] += 1
    if max(deltas) <= 1e-10:
        print("  SURVIVOR?!", F, ps, deltas)
print(f"3-bit uniform subsets with p_max < 0.5: total={tot_lt} | violated by Delta_0={viol_by[0]}, Delta_1={viol_by[1]}, Delta_2={viol_by[2]}")
