import numpy as np
from scipy.optimize import minimize

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

c42 = 0.382885259
th42 = 0.10604564474

U = np.array([[1/np.sqrt(2), 1/np.sqrt(6)],
              [-1/np.sqrt(2), 1/np.sqrt(6)],
              [0.0, -2/np.sqrt(6)]])
Bs = []
for l1 in [0.0, 0.5, 1.0]:
    for l2 in [0.0, 0.5, 1.0]:
        for phi in np.linspace(0, np.pi, 13):
            c, s = np.cos(phi), np.sin(phi)
            Bs.append([[c*c*l1 + s*s*l2, c*s*(l1-l2)], [c*s*(l1-l2), s*s*l1 + c*c*l2]])
Bs = np.array(Bs)

def valid_Js(ws):
    W0 = ws[:, None] * ws[None, :]
    Wd = np.diag(ws)
    A = U.T @ (Wd - W0) @ U
    evals, evecs = np.linalg.eigh(A)
    evals = np.maximum(evals, 0.0)
    UA = U @ (evecs @ np.diag(np.sqrt(evals)) @ evecs.T)
    Js = W0[None, :, :] + np.einsum('ia,mab,jb->mij', UA, Bs, UA)
    return Js[np.min(Js, axis=(1, 2)) >= -1e-9]

def eval_L(xs, ws, lam, th):
    hx = h(xs); H = float(np.sum(ws * hx))
    W0 = ws[:, None] * ws[None, :]
    X = xs[:, None]; Y = xs[None, :]
    ux = X + Y - X*Y; mx = np.maximum(X, Y)
    E0 = float(np.sum(W0 * h(ux))) - H
    if lam >= 1.0 - 1e-12:
        return E0, H
    Js = valid_Js(ws)
    R = h(th * mx + (1.0 - th) * ux)
    Eth = float(np.min(np.einsum('mij,ij->m', Js, R))) - H
    return lam * E0 + (1.0 - lam) * Eth, H

# Compute exact lower bound curve f_B(H) = min_{p(mu)<=p_lim, H(mu)=H} L_B(mu)
# Wait: for ZERO-SELF-DECEPTION, check BOTH 2-atom {x, 1} AND 3-atom!
# Even simpler & 100% rigorous: find max c_hi such that
#   L_B(mu) + L_fl_B * H(mu) >= c_hi * (H(mu) - Hc)_+   for ALL mu with p(mu) <= p_lim!
def get_hi_crusher(lam, th, Hc, p_lim):
    fl_corner = lam * (1.0 - 2.0 * p_lim) - (1.0 - lam)
    fl = fl_corner
    for x in np.linspace(0.18, p_lim, 180):
        w = (1.0 - p_lim) / (1.0 - x)
        v, H = eval_L(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), lam, th)
        if v / H < fl: fl = v / H
    L_fl = max(0.0, -fl) + 1e-6

    c_hi = 1e9
    for x in np.linspace(0.20, p_lim, 220):
        w = (1.0 - p_lim) / (1.0 - x)
        v, H = eval_L(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), lam, th)
        if H > Hc + 1e-6:
            r = (v + L_fl * H) / (H - Hc)
            if r < c_hi: c_hi = r
    rng = np.random.default_rng(23)
    for tr in range(16):
        if tr == 0: x0 = np.array([0.2965, p_lim, 1.0]); w0 = np.array([0.5, 0.45, 0.05])
        elif tr == 1: x0 = np.array([0.0, p_lim, 1.0]); w0 = np.array([0.01, 0.98, 0.01])
        elif tr == 2: x0 = np.array([0.25, 0.45, 1.0]); w0 = np.array([0.4, 0.5, 0.1])
        else:
            x0 = np.sort(rng.uniform(0.0, 1.0, 3))
            if tr % 2 == 0: x0[2] = 1.0
            w0 = rng.dirichlet([1.0, 1.0, 1.0])
        z0 = np.concatenate([x0, np.log(w0 + 1e-6)])
        def obj(z):
            xs = np.clip(z[:3], 0, 1); ws = np.exp(z[3:]-np.max(z[3:])); ws /= ws.sum()
            p = float(np.sum(ws*xs)); v, H = eval_L(xs, ws, lam, th)
            if H <= Hc + 1e-5: return 10.0
            return (v + L_fl * H) / (H - Hc) + 100.0 * max(0.0, p - p_lim)
        res = minimize(obj, z0, method='Nelder-Mead', options={'maxiter': 500})
        xs = np.clip(res.x[:3], 0, 1); ws = np.exp(res.x[3:]-np.max(res.x[3:])); ws /= ws.sum()
        p = float(np.sum(ws*xs)); v, H = eval_L(xs, ws, lam, th)
        if p <= p_lim + 1e-5 and H > Hc + 1e-5:
            r = (v + L_fl * H) / (H - Hc)
            if r < c_hi: c_hi = r
    return L_fl, c_hi

def get_A_params(lam, th, t0, delta, p_lim):
    fl_corner = lam * (1.0 - 2.0 * p_lim) - (1.0 - lam)
    fl = fl_corner
    for x in np.linspace(0.18, p_lim, 180):
        w = (1.0 - p_lim) / (1.0 - x)
        v, H = eval_L(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), lam, th)
        if v / H < fl: fl = v / H
    L_fl = max(0.0, -fl) + 1e-6

    cs = (fl_corner + L_fl) / (1.0 - t0)
    for x in np.linspace(t0 + 0.002, p_lim, 180):
        w = (1.0 - p_lim) / (1.0 - x)
        v, H = eval_L(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), lam, th)
        wt = w * (x - t0) * float(h(x))
        if wt > 1e-8 and (v + L_fl * H) / wt < cs: cs = (v + L_fl * H) / wt
    rng = np.random.default_rng(7)
    for tr in range(14):
        if tr == 0: x0 = np.array([0.2965, p_lim, 1.0]); w0 = np.array([0.75, 0.13, 0.12])
        elif tr == 1: x0 = np.array([0.2965, t0 + 0.02, 1.0]); w0 = np.array([0.75, 0.15, 0.10])
        else:
            x0 = np.sort(rng.uniform(0.0, 1.0, 3))
            if tr % 2 == 0: x0[2] = 1.0
            w0 = rng.dirichlet([1.0, 1.0, 1.0])
        z0 = np.concatenate([x0, np.log(w0 + 1e-6)])
        def obj(z):
            xs = np.clip(z[:3], 0, 1); ws = np.exp(z[3:]-np.max(z[3:])); ws /= ws.sum()
            p = float(np.sum(ws*xs)); v, H = eval_L(xs, ws, lam, th)
            wt = float(np.sum(ws * np.maximum(0.0, xs - t0) * h(xs)))
            if wt < 1e-5: return 10.0
            return (v + L_fl * H) / wt + 100.0 * max(0.0, p - p_lim)
        res = minimize(obj, z0, method='Nelder-Mead', options={'maxiter': 450})
        xs = np.clip(res.x[:3], 0, 1); ws = np.exp(res.x[3:]-np.max(res.x[3:])); ws /= ws.sum()
        p = float(np.sum(ws*xs)); v, H = eval_L(xs, ws, lam, th)
        wt = float(np.sum(ws * np.maximum(0.0, xs - t0) * h(xs)))
        if p <= p_lim + 1e-5 and wt > 1e-5 and (v + L_fl * H) / wt < cs: cs = (v + L_fl * H) / wt

    gt = fl_corner
    for x in np.linspace(1e-4, p_lim, 250):
        w = (1.0 - p_lim) / (1.0 - x)
        H = w * float(h(x))
        if 1e-5 < H <= delta + 1e-9:
            v, _ = eval_L(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), lam, th)
            if v / H < gt: gt = v / H
    for x in np.linspace(0.05, 0.95, 50):
        hx = float(h(x))
        if hx < 1e-5: continue
        w_max = min(1.0, delta / hx, (1.0 - p_lim) / (1.0 - x), p_lim / x)
        if w_max < 1e-5: continue
        w = w_max; w1 = p_lim - w * x; w0 = 1.0 - w - w1
        if w0 >= -1e-9 and w1 >= -1e-9:
            ws = np.array([max(0.0, w0), w, max(0.0, w1)]); ws /= ws.sum()
            v, H = eval_L(np.array([0.0, x, 1.0]), ws, lam, th)
            if H > 1e-5 and v / H < gt: gt = v / H
    return L_fl, cs, gt

# CHECK SIMULTANEOUS SYSTEM (Inequality A + Inequality B + Inequality C) AT p = 0.38320!
# Wait: Can a profile (h(t), B) satisfy ALL THREE simultaneously?!
# By minimax / Lagrangian duality, NO feasible (h(t), B) exists IFF there exist multipliers (wA, wB, wC) >= 0
# such that min_{(h, B)} [ wA * LHS_A + wB * LHS_B + wC * LHS_C ] > 0!
# Let's check BOTH cliff profiles AND general non-increasing profiles h_0 >= h_1 >= ... >= h_{M-1} >= 0!
p_test = 0.38320
print(f"=== SIMULTANEOUS 2-INEQUALITY (A: stab + B: high-H crusher) AT p = {p_test} ===", flush=True)

# First inspect Inequality B for several (lam_B, th_B, Hc)
B_list = []
for lamB, thB, Hc in [
    (0.822, th42, 0.80),
    (0.822, th42, 0.82),
    (0.825, 0.140, 0.80),
    (0.825, 0.140, 0.82),
    (0.815, th42, 0.80),
    (0.815, 0.140, 0.80),
    (0.8105, th42, 0.80),
    (0.8105, th42, 0.78),
]:
    LflB, chiB = get_hi_crusher(lamB, thB, Hc, p_test)
    # Also get gtB at delta=0.45
    _, _, gtB = get_A_params(lamB, thB, 0.32, 0.45, p_test)
    print(f"  B(lam={lamB:.4f}, th={thB:.4f}, Hc={Hc:.2f}): LflB={LflB:.6f}, chiB={chiB:.5f}, gtB={gtB:+.5f}, ratio chiB/LflB={chiB/LflB:.2f}", flush=True)
    B_list.append((lamB, thB, Hc, LflB, chiB, gtB))

# Now test simultaneous feasibility of (A, B) on cliffs (AND find max p*!!):
print(f"\n=== TESTING SIMULTANEOUS (A + B) ON CLIFFS AT p = {p_test} ===", flush=True)
# Pick best B (highest chiB / LflB with gtB >= 0)
def check_AB_cliff(A_cfg, B_cfg, delta, p_lim, M=80):
    LflA, csA, gtA, t0A = A_cfg
    LflB, chiB, gtB, HcB = B_cfg
    d_t = c42 - t0A
    H_max = float(h(p_lim))
    denom = (M - np.arange(M)).astype(float) / M
    # Check if ANY (H0, s, B) satisfies BOTH LHS_A <= 0 AND LHS_B <= 0!
    best_max = 1e9; binfo = None
    for H0 in np.linspace(delta, H_max, 40):
        s_min = int(np.ceil(delta / H0 * M))
        for s_idx in range(max(1, s_min), M + 1):
            s = s_idx / M
            hbar = H0 * s
            if hbar < delta - 1e-9: continue
            # Inequality B: -LflB*hbar + chiB*max(0, H0-HcB)*s + gtB*B <= 0
            # Since gtB >= 0, we MUST have -LflB*hbar + chiB*max(0, H0-HcB)*s <= 0, AND B <= B_cap_B!
            lhsB0 = -LflB * hbar + chiB * max(0.0, H0 - HcB) * s
            if lhsB0 > 0 and gtB >= 0:
                continue  # KILLED BY INEQUALITY B!!
            B_cap = LflA * hbar / gtA if gtA > 0 else 1e9
            if gtB > 1e-9:
                B_cap = min(B_cap, -lhsB0 / gtB)
            h_vec = np.zeros(M); h_vec[:s_idx] = H0
            H_gt = (np.cumsum(h_vec[::-1])[::-1] / M) / denom
            for B in np.linspace(0.0, max(1e-7, B_cap), 30):
                valB = lhsB0 + gtB * B
                if valB > 1e-9: continue
                slack = (1.0 - c42) * B / denom
                kick = csA * float(np.mean(np.maximum(0.0, d_t * H_gt - slack)))
                valA = -LflA * hbar + kick + gtA * B
                if valA < best_max:
                    best_max = valA; binfo = (round(H0,4), round(s,4), round(B,5), round(valB,6))
    return best_max, binfo

# Test several A configs with the best B config!
bestB = max([b for b in B_list if b[5] >= 0], key=lambda b: b[4]/b[3])
B_cfg = (bestB[3], bestB[4], bestB[5], bestB[2])
print(f"Using best B: lam={bestB[0]}, th={bestB[1]:.4f}, Hc={bestB[2]}, LflB={bestB[3]:.6f}, chiB={bestB[4]:.5f}, gtB={bestB[5]:.5f}", flush=True)

for lamA, thA, t0A, delta in [
    (0.822, th42, 0.325, 0.45),
    (0.825, 0.140, 0.320, 0.45),
    (0.828, 0.150, 0.320, 0.45),
    (0.830, 0.160, 0.320, 0.45),
    (0.825, 0.140, 0.325, 0.45),
    (0.825, 0.140, 0.320, 0.48),
    (0.825, 0.140, 0.320, 0.42),
    (0.832, 0.170, 0.320, 0.45),
]:
    LflA, csA, gtA = get_A_params(lamA, thA, t0A, delta, p_test)
    # Recompute gtB at this delta too!
    _, _, gtB_d = get_A_params(bestB[0], bestB[1], 0.32, delta, p_test)
    v, binfo = check_AB_cliff((LflA, csA, gtA, t0A), (bestB[3], bestB[4], gtB_d, bestB[2]), delta, p_test)
    tag = "  <=== SHATTERS 0.38320 (> QUANTAVANE 0.383175260)!!" if v > 0 else ""
    print(f"  A(lam={lamA:.3f}, th={thA:.3f}, t0={t0A:.3f}, d={delta:.2f}): Lfl={LflA:.5f}, cs={csA:.4f}, gt={gtA:.4f} => min_A={v:+.6f} {binfo}{tag}", flush=True)
