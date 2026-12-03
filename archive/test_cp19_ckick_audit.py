import numpy as np
from scipy.optimize import minimize

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

def K2(x, y):
    return h(x + y - x*y) - (1.0 - y)*h(x) - (1.0 - x)*h(y)

c42 = 0.382885259
th42 = 0.10604564474
lam42 = 1.0 / (2.0 * (1.0 - c42))

def F_mat(xs, th=th42, lam=lam42):
    X = xs[:, None]; Y = xs[None, :]
    mx = np.maximum(X, Y); ux = X + Y - X*Y
    return lam * K2(X, Y) + (1.0 - lam) * h(th * mx + (1.0 - th) * ux)

# Test 1: Direct adversarial attack on ratio <F, J> / int (z - t0)_+ h(z) dmu
# Especially test the dangerous 3-atom family: {0.2965, 1-eps, 1.0} with MAXIMUM off-diagonal coupling J_{1-eps, 1}!
print("=== TEST 1: EXPLICIT ATTACK ON {0.2965, 1-eps, 1.0} WITH MAX CORRELATION BETWEEN (1-eps) AND 1 ===")
for eps in [0.5, 0.2, 0.1, 0.05, 0.01, 0.001, 1e-4]:
    z = 1.0 - eps
    # Suppose mu = w0 d_0 + wa d_{0.2965} + wb d_z + w1 d_1, p = 0.3834
    # Try putting maximum correlation between z and 1:
    # In a 2-state mixture: state A = (1-q) d_0 + q d_z? Wait: J = sum_s r_s v_s v_s^T with sum r_s v_s = w!
    # That's ALWAYS valid: v_s >= 0, sum v_s = 1, J = sum r_s v_s v_s^T >= w w^T (Jensen!) and <= diag(w)!
    # Maximize coupling of z with 1: state 1 has {z, 1} ONLY! v_1 = [0, alpha, 1-alpha], state 2 has {0.2965} ONLY!
    # Wait: if state 1 = (1-u) d_z + u d_1 (with total prob r1), and state 2 = d_{0.2965} (with prob 1-r1):
    # Check p: r1 * ((1-u)*z + u*1) + (1-r1)*0.2965 <= 0.3834 => r1 <= (0.3834 - 0.2965) / (1 - eps*(1-u) - 0.2965) ~ 0.1235!
    # In state 1, J_{state1} = r1 * [ (1-u)^2, u(1-u); u(1-u), u^2 ]!
    # Since F(z, 1) = 0 and F(1, 1) = 0, <F, J> = r1 * (1-u)^2 * F(z, z)!!
    # WAIT A SECOND!! LOOK AT THAT:
    #   <F, J> = r1 * (1-u)^2 * F(z, z)
    #   int (x - t0)_+ h(x) dmu = r1 * (1-u) * (z - t0)_+ * h(z)
    #   RATIO = (1 - u) * F(z, z) / ((z - t0)_+ * h(z)) -> 0 AS u -> 1!!
    for u in [0.0, 0.5, 0.9, 0.99, 0.999]:
        r1 = (0.3834 - 0.2965) / (z*(1-u) + 1.0*u - 0.2965)
        wb = r1 * (1.0 - u)
        Fzz = float(F_mat(np.array([z]))[0, 0])
        FJ = r1 * (1.0 - u)**2 * Fzz
        t0 = 0.35
        num_int = wb * max(0.0, z - t0) * float(h(z))
        # Also compute actual H_req = F_mu(H_req)=0 capacity!
        # (z - c42)*wb*h(z) + (0.2965 - c42)*(H_req - wb*h(z)) = 0 => H_req = wb*h(z) * (z - 0.2965)/(c42 - 0.2965)
        H_req = wb * float(h(z)) * (z - 0.2965) / (c42 - 0.2965)
        if u in [0.0, 0.9, 0.999]:
            print(f"  eps={eps:.4f}, u={u:.3f}: r1={r1:.4f}, wb={wb:.6f}, H_req={H_req:.6f}, <F,J>={FJ:.2e}, <F,J>/H_req={FJ/max(H_req,1e-18):.6f}")
