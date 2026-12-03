import numpy as np

# Test whether J_{theta2}^{(i)} - J_{theta1}^{(i)} >= 0 (PSD!) on random n-bit probability distributions!
rng = np.random.default_rng(42)

def compute_J_mix(P, n, theta):
    # Returns list of (2^k x 2^k) prefix joint matrices J_k and conditional prob vectors x_k
    cond_p = []
    for k in range(n):
        m = 1 << k
        pr = P.reshape(1 << (n - 1 - k), 2, m).sum(axis=0)
        p0, p1 = pr[0], pr[1]
        tot = p0 + p1
        cond_p.append(np.where(tot > 1e-15, p1 / np.maximum(tot, 1e-15), 0.0))
    J = np.ones((1, 1), dtype=np.float64)
    Js = []
    for k in range(n):
        Js.append(J.copy())
        if k < n - 1:
            x = cond_p[k][:, None]
            y = cond_p[k][None, :]
            p11 = theta * np.minimum(x, y) + (1.0 - theta) * (x * y)
            p00 = theta * (1.0 - np.maximum(x, y)) + (1.0 - theta) * ((1.0 - x) * (1.0 - y))
            p10 = theta * np.maximum(0.0, x - y) + (1.0 - theta) * (x * (1.0 - y))
            p01 = theta * np.maximum(0.0, y - x) + (1.0 - theta) * ((1.0 - x) * y)
            row0 = np.concatenate([J * p00, J * p01], axis=1)
            row1 = np.concatenate([J * p10, J * p11], axis=1)
            J = np.concatenate([row0, row1], axis=0)
    return Js, cond_p

min_eig_overall = 1e9
for trial in range(50):
    n = 4
    P = rng.dirichlet(np.ones(1 << n) * 0.5)
    Js_0, _ = compute_J_mix(P, n, 0.0)
    Js_1, _ = compute_J_mix(P, n, 0.2)
    Js_2, _ = compute_J_mix(P, n, 0.6)
    Js_3, _ = compute_J_mix(P, n, 1.0)
    for k in range(n):
        for A, B in [(Js_1[k], Js_0[k]), (Js_2[k], Js_1[k]), (Js_3[k], Js_2[k])]:
            D = A - B
            e_min = float(np.linalg.eigvalsh(0.5 * (D + D.T))[0])
            if e_min < min_eig_overall:
                min_eig_overall = e_min

print(f"50 random 4-bit distributions, ALL k, ALL theta1 < theta2: min eig(J_th2 - J_th1) = {min_eig_overall:+.3e}")
