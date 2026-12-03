"""Integer prototype (mirrors a planned Lean checker) for the boundary strips of the pointwise inequalities.

Atoms (8):  z = (x, y, p_x, p_y, h(s), h(r), h(x), h(y)),  s = 1-(1-x)(1-y),  r = th*y + (1-th)*s.
Side of a coordinate in cell i (h = its h-atom, c = its coordinate atom, p = its psd atom):
   i = 0      : t_lin = h / h(g1),        t_psd = p   (= tau = sqrt(h/h(g1)))
   i = 43     : t_lin = 1 - h / h(g43),   t_psd = t_lin
   i = 32, 33 : t_lin = (c - g_i)/(g_{i+1}-g_i)
   otherwise  : t_lin = (h - h(g_i)) / (h(g_{i+1}) - h(g_i))
G = F(z) with F quadratic in z (exactly, for x <= y).
Box test (anchored mean-value form; exact for quadratic F):
   F(z) = F(a) + sum_k dF/dz_k((z+a)/2) (z_k - a_k),   a in Z  (any anchor point in the atom box Z),
   anchor a_k = lo/hi/mid of Z_k chosen from the sign of dF/dz_k over Z.
"""
import sys, os, time, json
from fractions import Fraction as Fr
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pc_proto"))
import int2_proto as P
from int2_proto import add, sub, mul, inv, neg, ONE, ZERO, ONEI, qI, dI, cert, cdiv, HJ

NZ = 8
X_, Y_, PX, PY, HS, HR, HX, HY = range(8)
HG = P.HG
G_I = P.G_I
gq = P.gq


class Lin:
    __slots__ = ("c", "a")
    def __init__(s, c=ZERO, a=None):
        s.c = c; s.a = a if a is not None else [ZERO] * NZ
    @staticmethod
    def var(k):
        a = [ZERO] * NZ; a[k] = ONEI; return Lin(ZERO, a)
    def __add__(s, o):
        if isinstance(o, Lin): return Lin(add(s.c, o.c), [add(p, q) for p, q in zip(s.a, o.a)])
        return Lin(add(s.c, o), s.a)
    def __sub__(s, o):
        if isinstance(o, Lin): return Lin(sub(s.c, o.c), [sub(p, q) for p, q in zip(s.a, o.a)])
        return Lin(sub(s.c, o), s.a)
    def scale(s, k): return Lin(mul(k, s.c), [mul(k, p) for p in s.a])


class Quad:
    __slots__ = ("c", "a", "q")
    def __init__(s, c=ZERO, a=None, q=None):
        s.c = c; s.a = a if a is not None else [ZERO] * NZ
        s.q = q if q is not None else [[ZERO] * NZ for _ in range(NZ)]
    @staticmethod
    def of(L): return Quad(L.c, list(L.a))
    @staticmethod
    def prod(A, B):
        R = Quad(mul(A.c, B.c), [add(mul(A.c, B.a[k]), mul(B.c, A.a[k])) for k in range(NZ)])
        for k in range(NZ):
            R.q[k][k] = mul(A.a[k], B.a[k])
            for l in range(k + 1, NZ):
                R.q[k][l] = add(mul(A.a[k], B.a[l]), mul(A.a[l], B.a[k]))
        return R
    def __add__(s, o):
        if isinstance(o, Lin): o = Quad.of(o)
        return Quad(add(s.c, o.c), [add(p, q) for p, q in zip(s.a, o.a)],
                    [[add(s.q[k][l], o.q[k][l]) for l in range(NZ)] for k in range(NZ)])
    def __neg__(s):
        return Quad(neg(s.c), [neg(p) for p in s.a], [[neg(p) for p in r] for r in s.q])
    def __sub__(s, o):
        if isinstance(o, Lin): o = Quad.of(o)
        return s + (-o)
    def scale(s, k):
        return Quad(mul(k, s.c), [mul(k, p) for p in s.a], [[mul(k, p) for p in r] for r in s.q])


def side(c, i, vc, vp, vh):
    hh = Lin.var(vh)
    if i == 0:
        tl = hh.scale(inv(HG[1])); tp = Lin.var(vp)
    elif i == 43:
        tl = Lin(ONEI) - hh.scale(inv(HG[43])); tp = tl
    elif i in (32, 33):
        tl = (Lin.var(vc) - G_I[i]).scale(inv(sub(G_I[i + 1], G_I[i]))); tp = tl
    else:
        tl = (hh - HG[i]).scale(inv(sub(HG[i + 1], HG[i]))); tp = tl
    om = Lin(ONEI) - tl; omp = Lin(ONEI) - tp
    out = {"tl": tl, "om": om, "tp": tp, "omp": omp, "h": hh, "c": Lin.var(vc)}
    for key in ("phi", "w", "v"):
        out[key] = om.scale(dI(c[key][i])) + tl.scale(dI(c[key][i + 1]))
    return out


def coeffs(name, which, i, j):
    c = cert(name)
    sx = side(c, i, X_, PX, HX); sy = side(c, j, Y_, PY, HY)
    Pq = Quad(); Sq = Quad()
    for a, ea in ((i, sx["omp"]), (i + 1, sx["tp"])):
        for b, eb in ((j, sy["omp"]), (j + 1, sy["tp"])):
            E = Quad.prod(ea, eb)
            Pq = Pq + E.scale(dI(c["P"][a, b])); Sq = Sq + E.scale(dI(c["S"][a, b]))
    phx, phy = sx["phi"], sy["phi"]
    hx, hy, hs, hr = sx["h"], sy["h"], Lin.var(HS), Lin.var(HR)
    X, Y = Lin.var(X_), Lin.var(Y_)
    if which == 1:
        return Quad.of(hr) - Pq - phx - phy
    hsum = (hx + hy).scale(P.HALF)
    Qv = (Quad.of(hs.scale(P.lam)) + (Pq + phx + phy).scale(P.oml) - hsum - Sq
          - Quad.prod(Lin(P.pl) - X, sy["w"]) - Quad.prod(Lin(P.pl) - Y, sx["w"]))
    if name == "Lfl":
        return Qv + hsum.scale(P.Lf)
    if name == "cs":
        g2 = Qv + hsum.scale(P.Lf)
        for k, sd in ((i, sx), (j, sy)):
            if k >= 19:
                g2 = g2 - Quad.prod(sd["c"] - P.t0, sd["h"]).scale(mul(P.cs_, P.HALF))
        return g2
    if name == "gt":
        return (Qv - hsum.scale(P.gt_) - Quad.prod(Lin(P.dl) - hx, sy["v"]) - Quad.prod(Lin(P.dl) - hy, sx["v"]))
    return (Qv + hsum.scale(P.Lf) - (hsum - P.Hc).scale(P.chi_)
            - Quad.prod(hx - P.Hc, sy["v"]) - Quad.prod(hy - P.Hc, sx["v"]))


def Mq(F, k, l):
    if k == l: return add(F.q[k][k], F.q[k][k])
    return F.q[min(k, l)][max(k, l)]


def Fval(F, z):
    t = F.c
    for k in range(NZ):
        t = add(t, mul(F.a[k], z[k]))
        for l in range(k, NZ):
            t = add(t, mul(F.q[k][l], mul(z[k], z[l])))
    return t


def Fgrad(F, z):
    out = []
    for k in range(NZ):
        t = F.a[k]
        for l in range(NZ):
            t = add(t, mul(Mq(F, k, l), z[l]))
        out.append(t)
    return out


# ---------------------------------------------------------------- atom enclosures
def hpt(q):
    """enclosure of h at the rational point q in [0,1]"""
    q = Fr(q)
    if q == 0 or q == 1: return ZERO
    m = min(q, 1 - q)
    if m < Fr(1, 2 ** 60):          # below resolution: h(m) in [0, h(2^-60)] (monotone)
        return (0, HJ(qI(Fr(1, 2 ** 60)), need_d=False).h[1])
    return HJ(qI(m), need_d=False).h


def hull(a, b): return (min(a[0], b[0]), max(a[1], b[1]))


def hrange(q0, q1):
    """enclosure of h over [q0, q1] (unimodal, max 1 at 1/2)"""
    if q1 <= Fr(1, 2): return (hpt(q0)[0], hpt(q1)[1])
    if q0 >= Fr(1, 2): return (hpt(q1)[0], hpt(q0)[1])
    return (min(hpt(q0)[0], hpt(q1)[0]), ONE)


def isqrt_lo(V):  # floor(sqrt(V/ONE)) scaled
    return P_isqrt(max(V, 0) * ONE)


def P_isqrt(n):
    import math
    return math.isqrt(n)


def sqrt_I(T):
    lo = P_isqrt(max(T[0], 0) * ONE)
    hi = P_isqrt(T[1] * ONE)
    if hi * hi < T[1] * ONE: hi += 1
    return (lo, hi)


TH = Fr(4, 25)


def atoms(i, j, x0, x1, y0, y1):
    s0 = 1 - (1 - x0) * (1 - y0); s1 = 1 - (1 - x1) * (1 - y1)
    r0 = TH * y0 + (1 - TH) * s0; r1 = TH * y1 + (1 - TH) * s1
    hx = hrange(x0, x1); hy = hrange(y0, y1)
    Z = [(qI(x0)[0], qI(x1)[1]), (qI(y0)[0], qI(y1)[1]), ZERO, ZERO, hrange(s0, s1), hrange(r0, r1), hx, hy]
    if i == 0:
        Z[PX] = sqrt_I(mul(hx, inv(HG[1])))
    if j == 0:
        Z[PY] = sqrt_I(mul(hy, inv(HG[1])))
    return Z


def half_hull(a, Z):
    """enclosure of (z + a)/2 for z in Z, a a point (lo == hi)"""
    return ((a[0] + Z[0]) // 2, cdiv(a[1] + Z[1], 2))


def box_lower(F, Z):
    """telescoping slope form:  F(z) - F(a) = sum_k (z_k - a_k) dF/dz_k(w_k),
       w_k = (z_0..z_{k-1}, (z_k+a_k)/2, a_{k+1}..)  (exact for quadratic F)"""
    D = Fgrad(F, Z)
    a = []
    for k in range(NZ):
        if D[k][0] >= 0: a.append((Z[k][0], Z[k][0]))
        elif D[k][1] <= 0: a.append((Z[k][1], Z[k][1]))
        else:
            m = (Z[k][0] + Z[k][1]) // 2; a.append((m, m))
    t = Fval(F, a)
    for k in range(NZ):
        w = Z[:k] + [half_hull(a[k], Z[k])] + a[k + 1:]
        Sk = Fgrad(F, w)[k]
        t = add(t, mul(Sk, sub(Z[k], a[k])))
    return t[0]


def box_lower_mv(F, Z):
    D = Fgrad(F, Z)
    a = []
    for k in range(NZ):
        if D[k][0] >= 0: a.append((Z[k][0], Z[k][0]))
        elif D[k][1] <= 0: a.append((Z[k][1], Z[k][1]))
        else:
            m = (Z[k][0] + Z[k][1]) // 2; a.append((m, m))
    t = Fval(F, a)
    for k in range(NZ):
        t = add(t, mul(D[k], sub(Z[k], a[k])))
    return t[0]


def run(task, maxd=60, budget=200000):
    """anisotropic bisection; returns (#box tests, #fails, tree-size)"""
    name, w, i, j = task
    F = coeffs(name, w, i, j)
    st = [(gq[i], gq[i + 1], gq[j], gq[j + 1], 0)]
    n = 0; fails = []
    while st:
        x0, x1, y0, y1, d = st.pop(); n += 1
        if n > budget: return n, ["budget"]
        lo = box_lower(F, atoms(i, j, x0, x1, y0, y1))
        if lo >= 0: continue
        if d >= maxd: fails.append((float(x0), float(x1), float(y0), float(y1))); continue
        xm = (x0 + x1) / 2; ym = (y0 + y1) / 2
        lx = min(box_lower(F, atoms(i, j, x0, xm, y0, y1)), box_lower(F, atoms(i, j, xm, x1, y0, y1)))
        ly = min(box_lower(F, atoms(i, j, x0, x1, y0, ym)), box_lower(F, atoms(i, j, x0, x1, ym, y1)))
        if lx >= ly: st += [(x0, xm, y0, y1, d + 1), (xm, x1, y0, y1, d + 1)]
        else: st += [(x0, x1, y0, ym, d + 1), (x0, x1, ym, y1, d + 1)]
    return n, fails


if __name__ == "__main__":
    for t in sys.argv[1:]:
        t = tuple(a if k == 0 else int(a) for k, a in enumerate(t.split(":")))
        t0 = time.time(); n, f = run(t)
        print(t, "boxes", n, "fails", len(f), f[:3], f"{time.time()-t0:.1f}s", flush=True)
