import numpy as np
from scipy.optimize import minimize

def h(x):
    x = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(x * np.log2(x) + (1.0 - x) * np.log2(1.0 - x)))

c42 = 0.3828852599668
th_star = 0.10604564474

def r_th(x, y, th):
    return th * np.maximum(x, y) + (1.0 - th) * (x + y - x * y)

# EXPLICIT EVIL TRICK TEST (D=2):
#   s1 ~ Bern(q1):
#     s1 = 1 (prob q1): B1 has y1 (e.g. 1.0), B2 has z2 (e.g. 0.0!)
#     s1 = 0 (prob 1-q1): B1 has x1 (e.g. 0.296), AND s2 ~ Bern(q2) splits B2 into:
#       s2 = 0 (prob 1-q2): B2 has x2 (e.g. >= c42)
#       s2 = 1 (prob q2):   B2 has y2 (e.g. 1.0)
#   Block weights: w1, w2 = 1 - w1.
#
#   Check Gear 1 (decoupled th=0 AND th=th*), Gear 2 (Thm42 at ALL nodes: root, s1=0, s1=1, (0,0), (0,1))!
#   Notice: on (s1=1), B2 has z2 = 0 => H(F_{s1=1}) = 0 => Gear 2 on s1=1 is trivially 0 <= 0!
#   On (s1=0, s2=0): B2 has x2 >= c42 => Gear 2 satisfied!
#   On (s1=0, s2=1): B2 has y2 = 1 => Gear 2 trivially satisfied!
#   On (s1=0): remaining blocks are B1 (marginal x1, H=h(x1)) AND B2 (marginal p2_0 = (1-q2)x2 + q2*y2, H2_0 = (1-q2)h(x2) + q2*h(y2))!
#     Gear 2 on s1=0:
#       w1*(1 - x1)*h(x1) + w2*(1 - p2_0)*H2_0 <= (1 - c42)*(w1*h(x1) + w2*H2_0)
#       <=> w1*(c42 - x1)*h(x1) <= w2*(p2_0 - c42)*H2_0 !!

def eval_evil(z, thetas=(0.0, th_star), g3_on=False):
    q1 = 1.0 / (1.0 + np.exp(-np.clip(z[0], -12, 12)))
    q2 = 1.0 / (1.0 + np.exp(-np.clip(z[1], -12, 12)))
    w1 = 1.0 / (1.0 + np.exp(-np.clip(z[2], -12, 12)))
    w2 = 1.0 - w1
    x1 = 1.0 / (1.0 + np.exp(-np.clip(z[3], -14, 14)))
    y1 = 1.0 / (1.0 + np.exp(-np.clip(z[4], -14, 14)))
    x2 = 1.0 / (1.0 + np.exp(-np.clip(z[5], -14, 14)))
    y2 = 1.0 / (1.0 + np.exp(-np.clip(z[6], -14, 14)))
    z2 = 1.0 / (1.0 + np.exp(-np.clip(z[7], -14, 14)))

    # Global marginals
    p1 = (1 - q1) * x1 + q1 * y1
    p2_0 = (1 - q2) * x2 + q2 * y2
    p2 = (1 - q1) * p2_0 + q1 * z2
    pmax = max(p1, p2)

    # Entropies
    H1 = (1 - q1) * h(x1) + q1 * h(y1)
    H2_0 = (1 - q2) * h(x2) + q2 * h(y2)
    H2 = (1 - q1) * H2_0 + q1 * h(z2)
    H_tot = w1 * H1 + w2 * H2

    viol = 0.0
    if H_tot < 0.05: viol += (0.05 - H_tot)

    # Gear 1: decoupled P x P on B1 (2 atoms: x1, y1) and B2 (3 atoms: x2, y2, z2)
    P1 = np.array([1 - q1, q1])
    X1 = np.array([x1, y1])
    P2 = np.array([(1 - q1)*(1 - q2), (1 - q1)*q2, q1])
    X2 = np.array([x2, y2, z2])
    W1_mat = np.outer(P1, P1)
    W2_mat = np.outer(P2, P2)
    for th in thetas:
        E1 = float(np.sum(W1_mat * h(r_th(X1[:, None], X1[None, :], th))))
        E2 = float(np.sum(W2_mat * h(r_th(X2[:, None], X2[None, :], th))))
        E_th = w1 * E1 + w2 * E2
        if E_th > H_tot: viol += (E_th - H_tot)

    # Gear 2: Thm42 at ALL nodes!
    # Leaf (0,0): x2 >= c42 if h(x2)>0
    v_00 = (c42 - x2) * h(x2)
    if v_00 > 0: viol += v_00
    v_01 = (c42 - y2) * h(y2)
    if v_01 > 0: viol += v_01
    # Node (s1=1): B1 has y1, B2 has z2
    v_1 = w1 * (c42 - y1) * h(y1) + w2 * (c42 - z2) * h(z2)
    if v_1 > 0: viol += v_1
    # Node (s1=0): B1 has x1, B2 has p2_0, H2_0
    v_0 = w1 * (c42 - x1) * h(x1) + w2 * (c42 - p2_0) * H2_0
    if v_0 > 0: viol += v_0
    # Root:
    v_r = w1 * (c42 - p1) * H1 + w2 * (c42 - p2) * H2
    if v_r > 0: viol += v_r

    # Optional Gear 3: F_{s1=0} U F_{s1=1} <= F_{s1=1} (for B2: P2_0 x z2 <= h(z2))
    if g3_on:
        P2_0 = np.array([1 - q2, q2])
        X2_0 = np.array([x2, y2])
        E01_B1 = float(h(x1 + y1 - x1 * y1))
        E01_B2 = float(np.sum(P2_0 * h(X2_0 + z2 - X2_0 * z2)))
        H_s1_1 = w1 * h(y1) + w2 * h(z2)
        if w1 * E01_B1 + w2 * E01_B2 > H_s1_1:
            viol += (w1 * E01_B1 + w2 * E01_B2 - H_s1_1)

    return pmax, viol, (q1, q2, w1, x1, y1, x2, y2, z2, p1, p2, H_tot)

def logit(p): return np.log(np.clip(p, 1e-5, 1-1e-5) / (1 - np.clip(p, 1e-5, 1-1e-5)))

for label, thetas, g3 in [
    ("EVIL TRICK: G1(0,th*) + G2(thm42) NO G3",   (0.0, th_star), False),
    ("EVIL TRICK: G1(all)   + G2(thm42) NO G3",   tuple(np.linspace(0, 1, 21)), False),
    ("EVIL TRICK: G1(0,th*) + G2(thm42) + G3",    (0.0, th_star), True),
]:
    best_p = 1.0; best_info = None
    rng = np.random.default_rng(777)
    for r in range(40):
        if r == 0:
            z0 = np.array([logit(0.15), logit(0.15), logit(0.5), logit(0.28), logit(0.999), logit(0.383), logit(0.999), logit(0.001)])
        elif r == 1:
            z0 = np.array([logit(0.20), logit(0.25), logit(0.6), logit(0.25), logit(0.999), logit(0.383), logit(0.999), logit(0.001)])
        elif r == 2:
            z0 = np.array([logit(0.12), logit(0.10), logit(0.7), logit(0.30), logit(0.999), logit(0.45), logit(0.999), logit(0.001)])
        else:
            z0 = rng.normal(0.0, 2.0, size=8)
        def loss(z):
            p, v, _ = eval_evil(z, thetas, g3)
            return p + 500.0 * v + 50000.0 * v * v
        res = minimize(loss, z0, method='Powell', options={'maxiter': 350, 'ftol': 1e-10})
        p, v, info = eval_evil(res.x, thetas, g3)
        if v < 1e-7 and p < best_p:
            best_p = p; best_info = info
    if best_info:
        q1, q2, w1, x1, y1, x2, y2, z2, p1, p2, H = best_info
        print(f"  {label:42s} | min pmax = {best_p:.9f} | H={H:.4f}", flush=True)
        print(f"     q1={q1:.4f} q2={q2:.4f} w1={w1:.4f} | B1=({x1:.4f},{y1:.4f}) B2=({x2:.4f},{y2:.4f} | s1=1:{z2:.4f})", flush=True)
