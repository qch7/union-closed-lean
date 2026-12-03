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
    if lam >= 1.0 - 1e-12: return E0, H
    Js = valid_Js(ws)
    R = h(th * mx + (1.0 - th) * ux)
    Eth = float(np.min(np.einsum('mij,ij->m', Js, R))) - H
    return lam * E0 + (1.0 - lam) * Eth, H

def get_Lfl(lam, th, p_lim):
    fl = lam * (1.0 - 2.0 * p_lim) - (1.0 - lam)
    for x in np.linspace(0.18, p_lim, 200):
        w = (1.0 - p_lim) / (1.0 - x)
        v, H = eval_L(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), lam, th)
        if v / H < fl: fl = v / H
    return max(0.0, -fl) + 1e-6

def get_cs(lam, th, t0, p_lim, L_fl):
    fl_corner = lam * (1.0 - 2.0 * p_lim) - (1.0 - lam)
    cs = (fl_corner + L_fl) / (1.0 - t0)
    src = "corner"
    for x in np.linspace(t0 + 0.001, p_lim, 220):
        w = (1.0 - p_lim) / (1.0 - x)
        v, H = eval_L(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), lam, th)
        wt = w * (x - t0) * float(h(x))
        if wt > 1e-8 and (v + L_fl * H) / wt < cs:
            cs = (v + L_fl * H) / wt; src = f"2at({x:.3f})"
    rng = np.random.default_rng(7)
    for tr in range(16):
        if tr == 0: x0 = np.array([0.2965, p_lim, 1.0]); w0 = np.array([0.75, 0.13, 0.12])
        elif tr == 1: x0 = np.array([0.2965, t0 + 0.015, 1.0]); w0 = np.array([0.75, 0.15, 0.10])
        elif tr == 2: x0 = np.array([0.2965, t0 + 0.04, 1.0]); w0 = np.array([0.75, 0.15, 0.10])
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
        res = minimize(obj, z0, method='Nelder-Mead', options={'maxiter': 500})
        xs = np.clip(res.x[:3], 0, 1); ws = np.exp(res.x[3:]-np.max(res.x[3:])); ws /= ws.sum()
        p = float(np.sum(ws*xs)); v, H = eval_L(xs, ws, lam, th)
        wt = float(np.sum(ws * np.maximum(0.0, xs - t0) * h(xs)))
        if p <= p_lim + 1e-5 and wt > 1e-5 and (v + L_fl * H) / wt < cs:
            cs = (v + L_fl * H) / wt; src = f"3at({np.round(xs,3)})"
    return cs, src

def get_gt(lam, th, delta, p_lim):
    gt = lam * (1.0 - 2.0 * p_lim) - (1.0 - lam)
    for x in np.linspace(1e-4, p_lim, 250):
        w = (1.0 - p_lim) / (1.0 - x)
        H = w * float(h(x))
        if 1e-5 < H <= delta + 1e-9:
            v, _ = eval_L(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), lam, th)
            if v / H < gt: gt = v / H
    for x in np.linspace(0.05, 0.95, 60):
        hx = float(h(x))
        if hx < 1e-5: continue
        w_max = min(1.0, delta / hx, (1.0 - p_lim) / (1.0 - x), p_lim / x)
        if w_max < 1e-5: continue
        for w in [w_max, 0.6 * w_max]:
            w1 = p_lim - w * x; w0 = 1.0 - w - w1
            if w0 >= -1e-9 and w1 >= -1e-9:
                ws = np.array([max(0.0, w0), w, max(0.0, w1)]); ws /= ws.sum()
                v, H = eval_L(np.array([0.0, x, 1.0]), ws, lam, th)
                if H > 1e-5 and v / H < gt: gt = v / H
    return gt

def get_chi(lam, th, Hc, p_lim, L_fl):
    chi = 1e9
    for x in np.linspace(0.20, p_lim, 220):
        w = (1.0 - p_lim) / (1.0 - x)
        v, H = eval_L(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), lam, th)
        if H > Hc + 1e-6:
            r = (v + L_fl * H) / (H - Hc)
            if r < chi: chi = r
    return chi

def check_AB_cliff(A_cfg, B_cfg, delta, p_lim, M=80):
    LflA, csA, gtA, t0A = A_cfg
    LflB, chiB, gtB, HcB = B_cfg
    d_t = c42 - t0A
    H_max = float(h(p_lim))
    denom = (M - np.arange(M)).astype(float) / M
    best_A = 1e9; binfo = None
    for H0 in np.linspace(delta, H_max, 45):
        s_min = int(np.ceil(delta / H0 * M))
        for s_idx in range(max(1, s_min), M + 1):
            s = s_idx / M; hbar = H0 * s
            if hbar < delta - 1e-9: continue
            lhsB0 = -LflB * hbar + chiB * max(0.0, H0 - HcB) * s
            if lhsB0 > 0 and gtB >= 0: continue
            B_cap = LflA * hbar / gtA if gtA > 0 else 1e9
            if gtB > 1e-9: B_cap = min(B_cap, -lhsB0 / gtB)
            h_vec = np.zeros(M); h_vec[:s_idx] = H0
            H_gt = (np.cumsum(h_vec[::-1])[::-1] / M) / denom
            for B in np.linspace(0.0, max(1e-7, B_cap), 30):
                valB = lhsB0 + gtB * B
                if valB > 1e-9: continue
                slack = (1.0 - c42) * B / denom
                kick = csA * float(np.mean(np.maximum(0.0, d_t * H_gt - slack)))
                valA = -LflA * hbar + kick + gtA * B
                if valA < best_A:
                    best_A = valA; binfo = (round(H0,4), round(s,4), round(B,5))
    return best_A, binfo

p_test = 0.38320
print(f"=== BOOSTER 1 + 2 SCAN AT p = {p_test} (QUANTAVANE RECORD = 0.383175260!) ===", flush=True)

# First scan B with larger th_B!
print("--- High-H Crusher B scan ---", flush=True)
bestB = None
for lamB, thB, Hc in [
    (0.825, 0.140, 0.82),
    (0.825, 0.180, 0.80),
    (0.825, 0.220, 0.78),
    (0.830, 0.200, 0.78),
    (0.835, 0.250, 0.76),
    (0.840, 0.300, 0.75),
    (0.825, 0.160, 0.80),
    (0.825, 0.160, 0.82),
]:
    LflB = get_Lfl(lamB, thB, p_test)
    chiB = get_chi(lamB, thB, Hc, p_test, LflB)
    # Max H0 allowed by B (with B_tail=0): -LflB*H0 + chiB*(H0 - Hc) = 0 => H0 = (chiB*Hc)/(chiB - LflB)
    H0_cap = (chiB * Hc) / (chiB - LflB) if chiB > LflB else 1.0
    print(f"  B(lam={lamB:.3f}, th={thB:.3f}, Hc={Hc:.2f}): LflB={LflB:.5f}, chiB={chiB:.5f} => H0_cap={H0_cap:.4f}", flush=True)
    if bestB is None or H0_cap < bestB[0]:
        bestB = (H0_cap, lamB, thB, Hc, LflB, chiB)

print(f"\nBest B crusher: lam={bestB[1]}, th={bestB[2]}, Hc={bestB[3]} => H0_cap={bestB[0]:.4f}!", flush=True)

print("\n--- Scanning t0 and (lamA, thA) and delta at p = 0.38320 ---", flush=True)
for lamA, thA in [(0.825, 0.140), (0.828, 0.150), (0.830, 0.160), (0.823, 0.130)]:
    LflA = get_Lfl(lamA, thA, p_test)
    for t0A in [0.295, 0.305, 0.312, 0.318]:
        csA, src = get_cs(lamA, thA, t0A, p_test, LflA)
        best_v = -1e9; best_d = None; best_info = None
        for delta in [0.35, 0.40, 0.44]:
            gtA = get_gt(lamA, thA, delta, p_test)
            gtB = get_gt(bestB[1], bestB[2], delta, p_test)
            v, info = check_AB_cliff((LflA, csA, gtA, t0A), (bestB[4], bestB[5], gtB, bestB[3]), delta, p_test)
            if v > best_v: best_v = v; best_d = delta; best_info = info
        tag = "  <=== SHATTERS 0.38320 (> QUANTAVANE!!) ===" if best_v > 0 else ""
        print(f"  A(lam={lamA:.3f}, th={thA:.3f}, t0={t0A:.3f}): Lfl={LflA:.5f}, cs={csA:.4f}({src}), cs*(c42-t0)={csA*(c42-t0A):.5f} => best(d={best_d})={best_v:+.6f} {best_info}{tag}", flush=True)
