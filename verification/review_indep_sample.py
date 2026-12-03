"""Independent (non-rigorous) audit sampler, written directly from lean/UCFormal/Numerics.lean.

Evaluates F42 and the 8 pointwise inequalities of PointwiseCerts (with the concrete witnesses
P(x,y)=e_psd(x)^T P e_psd(y), phi/w/v = piecewise interpolation in the h-coordinate, as stored in the npz)
on dense grids including log-spaced points near 0 and 1, in BOTH orders (x<y and x>y).
Shares NO code with the arb_stage*.py scripts.  Lowest values are re-evaluated with mpmath at 60 digits.
"""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
CERTS = _os.path.join(_os.path.dirname(_HERE), "certificates", "cp19_clean_certs_0383180.npz")
import numpy as np, mpmath as mp
from fractions import Fraction as Fr

mp.mp.dps = 60
d = np.load(CERTS)
g = [mp.mpf(Fr(str(round(float(v), 6))).numerator) / Fr(str(round(float(v), 6))).denominator for v in d["g"]]
K = len(g)


def hb(x):
    x = mp.mpf(x)
    if x <= 0 or x >= 1:
        return mp.mpf(0)
    return -(x * mp.log(x, 2) + (1 - x) * mp.log(1 - x, 2))


HG = [hb(v) for v in g]
lam42 = mp.mpf(500000000) / 617114741
th42 = mp.mpf(5302282237) / 50000000000
lamC = mp.mpf(209) / 250; thC = mp.mpf(4) / 25; plim = mp.mpf(19159) / 50000
t0 = mp.mpf(83) / 250


def K2(x, y):
    return hb(x + y - x * y) - (1 - y) * hb(x) - (1 - x) * hb(y)


def F42(x, y):
    return lam42 * K2(x, y) + (1 - lam42) * hb(th42 * max(x, y) + (1 - th42) * (x + y - x * y))


def Rth(t, x, y):
    return hb(t * max(x, y) + (1 - t) * (x + y - x * y))


def cell(x):
    for i in range(K - 1):
        if x <= g[i + 1]:
            return i
    return K - 2


def basis(x):
    i = cell(x)
    if i in (32, 33):
        tl = (x - g[i]) / (g[i + 1] - g[i])
    else:
        tl = (hb(x) - HG[i]) / (HG[i + 1] - HG[i])
    tp = mp.sqrt(hb(x) / HG[1]) if i == 0 else tl
    return i, tl, tp


def mk(name):
    P = d[f"{name}_P"]; S = d[f"{name}_S"]; phi = d[f"{name}_phi"]; w = d[f"{name}_w"]
    v = d[f"{name}_v"] if f"{name}_v" in d.files else np.zeros(K)
    M = lambda A, a, b: mp.mpf(float(A[a, b]))
    lin = lambda arr, i, tl: mp.mpf(float(arr[i])) * (1 - tl) + mp.mpf(float(arr[i + 1])) * tl

    def kern(A, bx, by):
        (i, _, tpx), (j, _, tpy) = bx, by
        ex = ((i, 1 - tpx), (i + 1, tpx)); ey = ((j, 1 - tpy), (j + 1, tpy))
        return sum(M(A, a, b) * ea * eb for a, ea in ex for b, eb in ey)

    def ev(x, y):
        x = mp.mpf(x); y = mp.mpf(y)
        bx, by = basis(x), basis(y)
        Pv = kern(P, bx, by); Sv = kern(S, bx, by)
        phx, phy = lin(phi, bx[0], bx[1]), lin(phi, by[0], by[1])
        wx, wy = lin(w, bx[0], bx[1]), lin(w, by[0], by[1])
        vx, vy = lin(v, bx[0], bx[1]), lin(v, by[0], by[1])
        hx, hy = hb(x), hb(y)
        G1 = Rth(thC, x, y) - Pv - phx - phy
        Q = lamC * Rth(0, x, y) + (1 - lamC) * (Pv + phx + phy) - (hx + hy) / 2 - Sv - (plim - x) * wy - (plim - y) * wx
        psi = lambda z, hz: max(z - t0, 0) * hz
        Lf = mp.mpf(33083) / 50000000
        if name == "Lfl":
            G2 = Q + Lf * (hx + hy) / 2
        elif name == "cs":
            G2 = Q + Lf * (hx + hy) / 2 - mp.mpf(94691) / 2000000 * (psi(x, hx) + psi(y, hy)) / 2
        elif name == "gt":
            G2 = Q - mp.mpf(152303) / 10000000 * (hx + hy) / 2 - (mp.mpf(3) / 10 - hx) * vy - (mp.mpf(3) / 10 - hy) * vx
        else:
            Hc = mp.mpf(21) / 25
            G2 = Q + Lf * (hx + hy) / 2 - mp.mpf(36061) / 2000000 * ((hx + hy) / 2 - Hc) - (hx - Hc) * vy - (hy - Hc) * vx
        return G1, G2, wx, vx
    return ev


def pts():
    lo = [mp.mpf(10) ** (-e / 4) for e in range(8, 64)]           # 1e-2 .. 1e-16 log-spaced
    mid = [mp.mpf(k) / 400 for k in range(1, 400)]
    s = set(lo) | set(1 - t for t in lo) | set(mid) | set(g) | {mp.mpf(0), mp.mpf(1)}
    s |= {gg + e for gg in g for e in (mp.mpf("1e-7"), -mp.mpf("1e-7")) if 0 < gg + e < 1}
    return sorted(s)


if __name__ == "__main__":
    import sys
    X = pts()
    if len(sys.argv) > 1 and sys.argv[1] == "coarse":
        X = X[::3]
    print("points per axis:", len(X), flush=True)
    worst = (mp.inf, None)
    for x in X:
        for y in X:
            f = F42(x, y)
            if f < worst[0]:
                worst = (f, (x, y))
    print("F42 min over grid:", mp.nstr(worst[0], 6), "at", [mp.nstr(t, 6) for t in worst[1]], flush=True)
    for name in ("Lfl", "cs", "gt", "chi"):
        ev = mk(name)
        w1 = (mp.inf, None); w2 = (mp.inf, None); neg = 0; signbad = 0
        for x in X:
            for y in X:
                G1, G2, wx, vx = ev(x, y)
                if G1 < w1[0]: w1 = (G1, (x, y))
                if G2 < w2[0]: w2 = (G2, (x, y))
                if G1 < 0 or G2 < 0: neg += 1
            _, _, wx, vx = ev(x, x)
            if wx < 0 or vx < 0: signbad += 1
        print(f"{name:>4}: min G1={mp.nstr(w1[0],6)} at {[mp.nstr(t,6) for t in w1[1]]}   "
              f"min G2={mp.nstr(w2[0],6)} at {[mp.nstr(t,6) for t in w2[1]]}   #neg={neg}  #w/v<0={signbad}", flush=True)
