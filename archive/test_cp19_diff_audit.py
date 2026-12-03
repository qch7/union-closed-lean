import numpy as np
import clarabel
from scipy import sparse

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

# Check 3-atom vs Clarabel gt(.35) and chi(Hc) directly!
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

def get_gt_3at(lam, th, delta, p_lim):
    gt = lam * (1.0 - 2.0 * p_lim) - (1.0 - lam)
    src = "corner"
    for x in np.linspace(1e-4, p_lim, 260):
        w = (1.0 - p_lim) / (1.0 - x)
        H = w * float(h(x))
        if 1e-5 < H <= delta + 1e-9:
            v, _ = eval_L(np.array([0.0, x, 1.0]), np.array([0.0, w, 1.0 - w]), lam, th)
            if v / H < gt: gt = v / H; src = f"2at({x:.3f})"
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
                if H > 1e-5 and v / H < gt: gt = v / H; src = f"3at0({x:.3f},w={w:.3f})"
    return gt, src

p_test = 0.38320
print("=== WHY DID CLARABEL gt(.35) DIFFER FROM 3-ATOM gt(.35)? ===", flush=True)
for lam, th in [(0.836, 0.160), (0.840, 0.170), (0.860, 0.10604564474), (0.822, 0.10604564474)]:
    gt3, src = get_gt_3at(lam, th, 0.35, p_test)
    # ALSO CHECK: What about mixing Moffat x=0.2965 with 1-eps (NO 0!)?
    # Wait: if you mix alpha*(Moffat at H=0.769) + (1-alpha)*(p*delta_1 + (1-p)*delta_0 at H=0)!
    # OH!! STOP EVERYTHING!! CHECK THAT MEASURE RIGHT NOW!!
    # mu = alpha * (w_m * delta_{0.2965} + (1-w_m) * delta_1) + (1-alpha) * ((1-p)*delta_0 + p*delta_1)!!
    # Its mean is STILL p! Its entropy is alpha * 0.769 = delta = 0.35!!
    w_m = (1.0 - p_test) / (1.0 - 0.2965)
    H_m = w_m * float(h(0.2965))
    alpha = 0.35 / H_m
    ws_mix = np.array([(1.0 - alpha) * (1.0 - p_test), alpha * w_m, alpha * (1.0 - w_m) + (1.0 - alpha) * p_test])
    v_mix, H_mix = eval_L(np.array([0.0, 0.2965, 1.0]), ws_mix, lam, th)
    print(f"  ({lam:.3f},{th:.3f}): 3at_gt(.35)={gt3:+.5f}({src}) | Moffat+01_mix={v_mix/H_mix:+.5f} (H={H_mix:.4f})", flush=True)
