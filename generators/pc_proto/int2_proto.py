"""Integer (fixed-point 2^-80) prototype of the second-order Taylor checker for the interior pointwise inequalities.

Mirrors what a kernel-computable Lean checker will do (Int/Nat only, logs by the atanh series of F42Comp).

Structure.  On a cell pair (i, j), 1 <= i <= j <= 42, every G = G1_r, G2_r is a QUADRATIC polynomial
    G(x,y) = F(z),   z = (x, y, h(x), h(y), h(s), h(r)),   s = x+y-xy,  r = th*y + (1-th)*s,
with constant coefficients (computed once per cell pair from the certificate data, as intervals).
Chain rule in directions u, v (off-diagonal: u=e_x, v=e_y; diagonal cells: coordinates (x, d=y-x), u=(1,1), v=(0,1)):
    G_u   = sum_k F_k(z) z_k,u
    G_uv  = sum_{k,l} F_kl z_k,u z_l,v + sum_k F_k(z) z_k,uv
Box test:  G(m) - |G_u(m)| ru - |G_v(m)| rv - (|H_uu| ru^2 + 2|H_uv| ru rv + |H_vv| rv^2)/2 >= 0,
Hessian H enclosed over the whole box.
Usage:  python int2_proto.py cs 2 24 24        (one task)
        python int2_proto.py all               (all interior tasks, multiprocessing)
"""
import sys, os, time, json
from fractions import Fraction as Fr
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
NPZ = np.load(os.path.join(ROOT, "certificates", "cp19_clean_certs_0383180.npz"))

P = 80
ONE = 1 << P
KTERMS = 26


def cdiv(a, b):
    return -((-a) // b)


# ---------------------------------------------------------------- logs (exact mirror of F42Comp.lnw / logPt)
def lnw(A, B, K=KTERMS):
    A2, B2 = A * A, B * B
    num, den, lo, hi = A, B, 0, 0
    for j in range(K):
        lo += (ONE * 2 * num) // (den * (2 * j + 1))
        hi += cdiv(ONE * 2 * num, den * (2 * j + 1))
        num *= A2; den *= B2
    hi += cdiv(ONE * B2 * 2 * num, (B2 - A2) * den * (2 * K + 1))
    return lo, hi


L2LO, L2HI = lnw(1, 3)
assert (L2LO, L2HI) == (837963523372001241319893, 837963523372001241319920)
LN2 = (L2LO, L2HI)


def logPt(m):
    assert m > 0
    e = m.bit_length() - 1
    p = 1 << e
    r = lnw(m - p, m + p)
    c = e - P
    if c >= 0:
        return r[0] + c * L2LO, r[1] + c * L2HI
    return r[0] + c * L2HI, r[1] + c * L2LO


# ---------------------------------------------------------------- interval arithmetic on (lo, hi)
def add(X, Y): return (X[0] + Y[0], X[1] + Y[1])
def sub(X, Y): return (X[0] - Y[1], X[1] - Y[0])
def neg(X): return (-X[1], -X[0])


def mul(X, Y):
    ps = (X[0] * Y[0], X[0] * Y[1], X[1] * Y[0], X[1] * Y[1])
    return (min(ps) // ONE, cdiv(max(ps), ONE))


def inv(Y):
    """1/Y for 0 < Y or Y < 0"""
    if Y[1] < 0:
        return neg(inv(neg(Y)))
    assert Y[0] > 0
    return ((ONE * ONE) // Y[1], cdiv(ONE * ONE, Y[0]))


def div(X, Y): return mul(X, inv(Y))
def amax(X): return max(abs(X[0]), abs(X[1]))
def sym(X): a = amax(X); return (-a, a)


ZERO = (0, 0); ONEI = (ONE, ONE)


def qI(q):
    q = Fr(q); return ((q.numerator * ONE) // q.denominator, cdiv(q.numerator * ONE, q.denominator))


def lnI(T):
    return (logPt(T[0])[0], logPt(T[1])[1])


class HJ:
    """h (bits) and its derivatives over an interval T in (0,1)"""
    __slots__ = ("h", "d1", "d2")

    def __init__(s, T, need_h=True, need_d=True):
        assert 0 < T[0] and T[1] < ONE, T
        Om = sub(ONEI, T)
        Lt = lnI(T); Lo = lnI(Om)
        s.h = div(sub(neg(mul(T, Lt)), mul(Om, Lo)), LN2) if need_h else None
        s.d1 = div(sub(Lo, Lt), LN2) if need_d else None              # h'(t)
        s.d2 = neg(inv(mul(LN2, mul(T, Om)))) if need_d else None     # h''(t) = -1/(ln2 t (1-t))


# ---------------------------------------------------------------- data
gq = [Fr(str(round(float(v), 6))) for v in NPZ["g"]]
G_I = [qI(q) for q in gq]
HG = [None] + [HJ(G_I[k], need_d=False).h for k in range(1, 44)] + [None]
lam = qI(Fr(209, 250)); oml = qI(1 - Fr(209, 250)); th = qI(Fr(4, 25)); omth = qI(1 - Fr(4, 25))
pl = qI(Fr(19159, 50000)); t0 = qI(Fr(83, 250)); dl = qI(Fr(3, 10)); Hc = qI(Fr(21, 25))
Lf = qI(Fr(33083, 50_000_000)); cs_ = qI(Fr(94691, 2_000_000)); gt_ = qI(Fr(152303, 10_000_000))
chi_ = qI(Fr(36061, 2_000_000)); HALF = qI(Fr(1, 2))


def dI(f):
    """exact dyadic float (multiple of 2^-96) -> interval at scale 2^-80"""
    q = Fr(float(f)); m = q * 2 ** 96
    assert m.denominator == 1
    return qI(q)


CERT = {}


def cert(name):
    if name not in CERT:
        c = {k: NPZ[f"{name}_{k}"] for k in ("P", "S", "phi", "w")}
        c["v"] = NPZ[f"{name}_v"] if f"{name}_v" in NPZ.files else np.zeros(45)
        CERT[name] = c
    return CERT[name]


# ---------------------------------------------------------------- affine / quadratic forms in z (6 variables)
NZ = 6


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
    """c + sum a_k z_k + sum_{k<=l} q[k][l] z_k z_l"""
    __slots__ = ("c", "a", "q")

    def __init__(s, c=ZERO, a=None, q=None):
        s.c = c; s.a = a if a is not None else [ZERO] * NZ
        s.q = q if q is not None else [[ZERO] * NZ for _ in range(NZ)]

    @staticmethod
    def of(L):
        return Quad(L.c, list(L.a))

    @staticmethod
    def prod(A, B):
        """A*B for affine A, B"""
        R = Quad(mul(A.c, B.c), [add(mul(A.c, B.a[k]), mul(B.c, A.a[k])) for k in range(NZ)])
        for k in range(NZ):
            for l in range(NZ):
                t = mul(A.a[k], B.a[l])
                if t == ZERO: continue
                kk, ll = min(k, l), max(k, l)
                R.q[kk][ll] = add(R.q[kk][ll], t)
        return R

    def __add__(s, o):
        if isinstance(o, Lin): o = Quad.of(o)
        if isinstance(o, Quad):
            return Quad(add(s.c, o.c), [add(p, q) for p, q in zip(s.a, o.a)],
                        [[add(s.q[k][l], o.q[k][l]) for l in range(NZ)] for k in range(NZ)])
        return Quad(add(s.c, o), s.a, s.q)

    def __neg__(s):
        return Quad(neg(s.c), [neg(p) for p in s.a], [[neg(p) for p in r] for r in s.q])

    def __sub__(s, o):
        if isinstance(o, Lin): o = Quad.of(o)
        return s + (-o) if isinstance(o, Quad) else Quad(sub(s.c, o), s.a, s.q)

    def scale(s, k):
        return Quad(mul(k, s.c), [mul(k, p) for p in s.a], [[mul(k, p) for p in r] for r in s.q])


X_, Y_, HX, HY, HS, HR = range(6)


def side(c, i, var_t, var_h):
    """affine forms of tl, h, phi, w, v for a coordinate in cell i (1 <= i <= 42) -> dict of Lin.
       The z-variable var_h is   tl              (ordinary cells; then h = HG_i + W_i tl),
                                 h(coordinate)   (cells 32, 33; then tl is affine in the coordinate)."""
    if i in (32, 33):
        W = sub(G_I[i + 1], G_I[i])
        tl = (Lin.var(var_t) - G_I[i]).scale(inv(W))
        hh = Lin.var(var_h)
    else:
        W = sub(HG[i + 1], HG[i])
        tl = Lin.var(var_h)
        hh = Lin(HG[i]) + tl.scale(W)
    one_m = Lin(ONEI) - tl
    out = {"tl": tl, "om": one_m, "h": hh}
    for key in ("phi", "w", "v"):
        out[key] = one_m.scale(dI(c[key][i])) + tl.scale(dI(c[key][i + 1]))
    return out


def coeffs(name, which, i, j):
    """F as a Quad for G on cell pair (i, j), x <= y"""
    c = cert(name)
    sx = side(c, i, X_, HX); sy = side(c, j, Y_, HY)
    Pq = Quad(); Sq = Quad()
    for a, ea in ((i, sx["om"]), (i + 1, sx["tl"])):
        for b, eb in ((j, sy["om"]), (j + 1, sy["tl"])):
            E = Quad.prod(ea, eb)
            Pq = Pq + E.scale(dI(c["P"][a, b]))
            Sq = Sq + E.scale(dI(c["S"][a, b]))
    phx, phy = sx["phi"], sy["phi"]
    hx, hy, hs, hr = sx["h"], sy["h"], Lin.var(HS), Lin.var(HR)
    X, Y = Lin.var(X_), Lin.var(Y_)
    if which == 1:
        return Quad.of(hr) - Pq - phx - phy
    hsum = (hx + hy).scale(HALF)
    Qv = (Quad.of(hs.scale(lam)) + (Pq + phx + phy).scale(oml) - hsum - Sq
          - Quad.prod(Lin(pl) - X, sy["w"]) - Quad.prod(Lin(pl) - Y, sx["w"]))
    if name == "Lfl":
        return Qv + hsum.scale(Lf)
    if name == "cs":
        g2 = Qv + hsum.scale(Lf)
        for k, var_t, sd in ((i, X_, sx), (j, Y_, sy)):
            if k >= 19:                                   # psi = (t - t0) h(t)
                g2 = g2 - Quad.prod(Lin.var(var_t) - t0, sd["h"]).scale(mul(cs_, HALF))
        return g2
    if name == "gt":
        return (Qv - hsum.scale(gt_) - Quad.prod(Lin(dl) - hx, sy["v"]) - Quad.prod(Lin(dl) - hy, sx["v"]))
    return (Qv + hsum.scale(Lf) - (hsum - Hc).scale(chi_)
            - Quad.prod(hx - Hc, sy["v"]) - Quad.prod(hy - Hc, sx["v"]))


def full_q(F):
    """symmetric second-derivative matrix F_kl = d^2F/dz_k dz_l"""
    M = [[ZERO] * NZ for _ in range(NZ)]
    for k in range(NZ):
        for l in range(k, NZ):
            if k == l:
                M[k][k] = add(F.q[k][k], F.q[k][k])
            else:
                M[k][l] = F.q[k][l]; M[l][k] = F.q[k][l]
    return M


# ---------------------------------------------------------------- z and its derivatives
def zjet(X, Y, u, v, i, j, need_h=True):
    """values z (if need_h), first derivatives z_u, z_v and second z_uu, z_uv, z_vv over the box X x Y.
       u, v: integer direction vectors (ux, uy)."""
    U = sub(ONEI, X); V = sub(ONEI, Y)
    S = sub(ONEI, mul(U, V))
    R = add(mul(th, Y), mul(omth, S))
    hx, hy, hs, hr = HJ(X, need_h), HJ(Y, need_h), HJ(S, need_h), HJ(R, need_h)
    # third/fourth z-components: tl (ordinary cells) or h (cells 32, 33)
    def kvar(k, H, T):
        if k in (32, 33):
            return (H.h if need_h else None), H.d1, H.d2
        iw = inv(sub(HG[k + 1], HG[k]))
        return ((mul(sub(H.h, HG[k]), iw) if need_h else None), mul(H.d1, iw), mul(H.d2, iw))
    kx = kvar(i, hx, X); ky = kvar(j, hy, Y)
    z = [X, Y, kx[0], ky[0], hs.h, hr.h] if need_h else None

    def ivec(k): return (k * ONE, k * ONE)

    def lin_dir(w):
        sw = add(mul(V, ivec(w[0])), mul(U, ivec(w[1])))           # s_w = (1-y) wx + (1-x) wy
        rw = add(mul(th, ivec(w[1])), mul(omth, sw))
        return sw, rw

    su, ru = lin_dir(u); sv, rv = lin_dir(v)

    def first(w, sw, rw):
        return [ivec(w[0]), ivec(w[1]), mul(kx[1], ivec(w[0])), mul(ky[1], ivec(w[1])),
                mul(hs.d1, sw), mul(hr.d1, rw)]

    zu = first(u, su, ru); zv = first(v, sv, rv)

    def second(a, b, sa, sb, ra, rb):
        sab = ivec(-(a[0] * b[1] + a[1] * b[0]))
        rab = mul(omth, sab)
        return [ZERO, ZERO, mul(kx[2], ivec(a[0] * b[0])), mul(ky[2], ivec(a[1] * b[1])),
                add(mul(hs.d2, mul(sa, sb)), mul(hs.d1, sab)),
                add(mul(hr.d2, mul(ra, rb)), mul(hr.d1, rab))]

    zuu = second(u, u, su, su, ru, ru); zuv = second(u, v, su, sv, ru, rv); zvv = second(v, v, sv, sv, rv, rv)
    return z, zu, zv, zuu, zuv, zvv


def Fval(F, z):
    t = F.c
    for k in range(NZ):
        t = add(t, mul(F.a[k], z[k]))
    for k in range(NZ):
        for l in range(k, NZ):
            if F.q[k][l] != ZERO:
                t = add(t, mul(F.q[k][l], mul(z[k], z[l])))
    return t


def Fgrad(F, M, z):
    return [add(F.a[k], sum_I(mul(M[k][l], z[l]) for l in range(NZ))) for k in range(NZ)]


def sum_I(it):
    t = ZERO
    for x in it: t = add(t, x)
    return t


def deriv1(Fk, zu):
    return sum_I(mul(Fk[k], zu[k]) for k in range(NZ))


def deriv2(Fk, M, za, zb, zab):
    t = sum_I(mul(Fk[k], zab[k]) for k in range(NZ))
    for k in range(NZ):
        for l in range(NZ):
            if M[k][l] != ZERO:
                t = add(t, mul(M[k][l], mul(za[k], zb[l])))
    return t


# ---------------------------------------------------------------- boxes
def fl(q): return (q.numerator * ONE) // q.denominator
def ce(q): return cdiv(q.numerator * ONE, q.denominator)


def box_ok(F, M, diag, i, j, gi, Wx, gj, Wy, L, a, b):
    sc = Fr(1, 2 ** L)
    x0 = gi + Wx * a * sc; x1 = gi + Wx * (a + 1) * sc
    if diag:
        d0 = Wx * b * sc; d1 = Wx * (b + 1) * sc
        y0, y1 = x0 + d0, x1 + d1
        u, v = (1, 1), (0, 1)
        mx = (x0 + x1) / 2; my = mx + (d0 + d1) / 2
        ru = (x1 - x0) / 2; rv = (d1 - d0) / 2
    else:
        y0 = gj + Wy * b * sc; y1 = gj + Wy * (b + 1) * sc
        u, v = (1, 0), (0, 1)
        mx = (x0 + x1) / 2; my = (y0 + y1) / 2
        ru = (x1 - x0) / 2; rv = (y1 - y0) / 2
    Xm = (fl(mx), ce(mx)); Ym = (fl(my), ce(my))
    z, zu, zv, _, _, _ = zjet(Xm, Ym, u, v, i, j)
    Gm = Fval(F, z)
    Fk = Fgrad(F, M, z)
    Gu = deriv1(Fk, zu); Gv = deriv1(Fk, zv)
    Xb = (fl(x0), ce(x1)); Yb = (fl(y0), ce(y1))
    zb, zbu, zbv, zuu, zuv, zvv = zjet(Xb, Yb, u, v, i, j)
    Fb = Fgrad(F, M, zb)
    Huu = deriv2(Fb, M, zbu, zbu, zuu); Huv = deriv2(Fb, M, zbu, zbv, zuv); Hvv = deriv2(Fb, M, zbv, zbv, zvv)
    RU = ce(ru); RV = ce(rv)
    lo = (Gm[0] - mul((amax(Gu), amax(Gu)), (RU, RU))[1] - mul((amax(Gv), amax(Gv)), (RV, RV))[1]
          - (mul((amax(Huu), amax(Huu)), mul((RU, RU), (RU, RU)))[1]
             + 2 * mul((amax(Huv), amax(Huv)), mul((RU, RU), (RV, RV)))[1]
             + mul((amax(Hvv), amax(Hvv)), mul((RV, RV), (RV, RV)))[1]) // 2 - 1)
    return lo >= 0


def run(task, budget=2_000_000, maxL=40):
    name, which, i, j = task
    F = coeffs(name, which, i, j); M = full_q(F)
    diag = i == j
    gi, gi1, gj, gj1 = gq[i], gq[i + 1], gq[j], gq[j + 1]
    Wx = gi1 - gi; Wy = Wx if diag else gj1 - gj
    stack = [(0, 0, 0)]; nbox = 0; und = 0
    while stack:
        L, a, b = stack.pop(); nbox += 1
        if nbox > budget:
            return nbox, "budget"
        if diag:
            sc = Fr(1, 2 ** L)
            if gi + Wx * a * sc + Wx * b * sc > gi1:
                continue
        try:
            ok = box_ok(F, M, diag, i, j, gi, Wx, gj, Wy, L, a, b)
        except AssertionError:
            ok = False
        if ok:
            continue
        if L >= maxL:
            und += 1; continue
        for da in (0, 1):
            for db in (0, 1):
                stack.append((L + 1, 2 * a + da, 2 * b + db))
    return nbox, und


def work(task):
    t = time.time(); nb, und = run(task)
    return list(task), nb, und, time.time() - t


if __name__ == "__main__":
    if sys.argv[1] == "all":
        import multiprocessing as mp
        tasks = [(nm, w, i, j) for nm in ("Lfl", "cs", "gt", "chi") for w in (1, 2)
                 for i in range(1, 43) for j in range(i, 43)]
        t0_ = time.time()
        with mp.Pool(int(os.environ.get("NPROC", "12"))) as pool:
            res = pool.map(work, tasks, chunksize=2)
        res.sort(key=lambda r: -r[1])
        json.dump(res, open(os.path.join(os.path.dirname(__file__), "int2_all.json"), "w"))
        tot = sum(r[1] for r in res)
        bad = [r for r in res if r[2] != 0]
        print(f"total boxes {tot}  tasks {len(res)}  undecided/budget {len(bad)}  wall {time.time()-t0_:.0f}s"
              f"  cpu {sum(r[3] for r in res):.0f}s")
        for nm in ("Lfl", "cs", "gt", "chi"):
            for w in (1, 2):
                print(nm, w, sum(r[1] for r in res if r[0][0] == nm and r[0][1] == w))
        print("top", res[:8]); print("bad", bad[:10])
    else:
        task = (sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
        t = time.time(); r = run(task)
        print(task, "boxes", r, f"{time.time()-t:.1f}s")
