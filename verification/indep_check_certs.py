"""Independent re-check of the 4 continuum certificates, written from the Blueprint's definitions
(Theorem48_Blueprint.md section 2), NOT from the original verifier code.

Checks, for r in {Lfl, cs, gt, chi}:
  * P_r >= 0, S_r >= 0 (eigenvalues),  w_r >= 0, v_r >= 0
  * G1_r(x,y) >= 0 and G2_r(x,y) >= 0  on a dense grid of [0,1]^2.
This is floating-point sampling, i.e. strong evidence, not a proof.
"""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
CERTS = _os.path.join(_os.path.dirname(_HERE), "certificates", "cp19_clean_certs_0383180.npz")
import numpy as np

d = np.load(CERTS)
g = d["g"]; lam = float(d["lam"]); th = float(d["th"]); t0 = float(d["t0"])
delta = float(d["delta"]); Hc = float(d["Hc"]); p = float(d["p_lim"])
L = float(d["Lfl_cert"]); cs = float(d["cs_cert"]); gt = float(d["gt_cert"]); chi = float(d["chi_cert"])
K = len(g)
assert K == 45


def h(x):
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    m = (x > 0) & (x < 1)
    xm = x[m]
    out[m] = -(xm * np.log2(xm) + (1 - xm) * np.log2(1 - xm))
    return out


hg = h(g)


def bases(xs):
    n = len(xs)
    El = np.zeros((n, K)); Ep = np.zeros((n, K))
    idx = np.clip(np.searchsorted(g, xs, side="right") - 1, 0, K - 2)
    for a, (x, i) in enumerate(zip(xs, idx)):
        if i in (32, 33):
            t = (x - g[i]) / (g[i + 1] - g[i])
        else:
            t = (h(np.array([x]))[0] - hg[i]) / (hg[i + 1] - hg[i])
        t = min(max(t, 0.0), 1.0)
        El[a, i] = 1 - t; El[a, i + 1] = t
        if i == 0:
            tp = np.sqrt(max(h(np.array([x]))[0] / hg[1], 0.0))
            tp = min(tp, 1.0)
            Ep[a, 0] = 1 - tp; Ep[a, 1] = tp
        else:
            Ep[a] = El[a]
    return El, Ep


# grid: uniform + log-spaced near 0 and 1 + all knots (+- tiny offsets)
u = np.linspace(0, 1, 2401)
lg = np.logspace(-9, -2, 120)
xs = np.unique(np.concatenate([u, lg, 1 - lg, g, np.clip(g + 1e-7, 0, 1), np.clip(g - 1e-7, 0, 1)]))
El, Ep = bases(xs)
hx = h(xs)
X, Y = np.meshgrid(xs, xs, indexing="ij")
hX, hY = hx[:, None], hx[None, :]
R0 = h(X + Y - X * Y)
Rth = h(th * np.maximum(X, Y) + (1 - th) * (X + Y - X * Y))
psi = np.maximum(xs - t0, 0) * hx
psX, psY = psi[:, None], psi[None, :]

print(f"grid points per axis: {len(xs)}  ({len(xs)**2/1e6:.1f}M pairs)")
worst_all = {}
for r in ("Lfl", "cs", "gt", "chi"):
    P = d[f"{r}_P"]; S = d[f"{r}_S"]; ph = d[f"{r}_phi"]; w = d[f"{r}_w"]
    v = d[f"{r}_v"] if f"{r}_v" in d.files else np.zeros(K)
    eP = np.linalg.eigvalsh((P + P.T) / 2).min(); eS = np.linalg.eigvalsh((S + S.T) / 2).min()
    sym = max(abs(P - P.T).max(), abs(S - S.T).max())
    Pxy = Ep @ P @ Ep.T; Sxy = Ep @ S @ Ep.T
    phx = (El @ ph)[:, None]; phy = (El @ ph)[None, :]
    wx = (El @ w)[:, None]; wy = (El @ w)[None, :]
    vx = (El @ v)[:, None]; vy = (El @ v)[None, :]
    G1 = Rth - Pxy - phx - phy
    Q = (lam * R0 + (1 - lam) * (Pxy + phx + phy) - (hX + hY) / 2 - Sxy
         - (p - X) * wy - (p - Y) * wx)
    if r == "Lfl":
        G2 = Q + L * (hX + hY) / 2
    elif r == "cs":
        G2 = Q + L * (hX + hY) / 2 - cs * (psX + psY) / 2
    elif r == "gt":
        G2 = Q - gt * (hX + hY) / 2 - (delta - hX) * vy - (delta - hY) * vx
    else:
        G2 = (Q + L * (hX + hY) / 2 - chi * ((hX + hY) / 2 - Hc)
              - (hX - Hc) * vy - (hY - Hc) * vx)
    i1 = np.unravel_index(np.argmin(G1), G1.shape); i2 = np.unravel_index(np.argmin(G2), G2.shape)
    print(f"[{r:>3}] min eig P={eP:+.2e} S={eS:+.2e} | asym={sym:.1e} | min w={w.min():+.1e} min v={v.min():+.1e}")
    print(f"      min G1 = {G1.min():+.3e} at (x,y)=({xs[i1[0]]:.6g},{xs[i1[1]]:.6g})")
    print(f"      min G2 = {G2.min():+.3e} at (x,y)=({xs[i2[0]]:.6g},{xs[i2[1]]:.6g})")
    far = (X + Y) > 1e-3
    far2 = (X + Y) < 2 - 1e-3
    for nm, G in (("G1", G1), ("G2", G2)):
        mask = far & far2
        print(f"      {nm}: min away from corners (0,0),(1,1) = {G[mask].min():+.3e} ; "
              f"#points < -1e-12: {(G < -1e-12).sum()}  min overall {G.min():+.3e}")
    # negative control: weaken the certified constant -> the inequality should now FAIL somewhere
    if r == "Lfl":
        Gc = Q + 0.7 * L * (hX + hY) / 2; lab = "L_fl x0.7"
    elif r == "cs":
        Gc = Q + L * (hX + hY) / 2 - 1.3 * cs * (psX + psY) / 2; lab = "c_s x1.3"
    elif r == "gt":
        Gc = Q - 1.3 * gt * (hX + hY) / 2 - (delta - hX) * vy - (delta - hY) * vx; lab = "g_t x1.3"
    else:
        Gc = (Q + L * (hX + hY) / 2 - 1.3 * chi * ((hX + hY) / 2 - Hc)
              - (hX - Hc) * vy - (hY - Hc) * vx); lab = "chi x1.3"
    print(f"      control ({lab}): #points < -1e-9 = {(Gc < -1e-9).sum()}, min = {Gc.min():+.3e}")
    worst_all[r] = (G1.min(), G2.min())

print("\nOVERALL min over all 8 inequalities:", min(min(a) for a in worst_all.values()))
