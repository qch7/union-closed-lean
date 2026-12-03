"""Arb (python-flint) rigorous re-verification of Lemma L1.4 (F42 >= 0), written from the Blueprint's statement.

 F42(x,y) = lam*K2(x,y) + (1-lam)*h(r(x,y)),  K2 = h(s)-(1-y)h(x)-(1-x)h(y),  s=x+y-xy,
 r = theta*max(x,y)+(1-theta)*s,  lam=1/(2(1-c42)), theta=5302282237/5e10, c42=382885259/1e9.

Interior region  [a,b]^2 cap {x<=y}  (a = 9.5e-5, b = 1-9.5e-5, slightly LARGER than the blueprint's [1e-4, 1-1e-4]):
   coordinates (x, d=y-x), d>=0, so max(x,y)=y and F is smooth on each box;
   mean-value (centred) form:  F(box) subset F(mid) + Gx(box)*(X-mx) + Gd(box)*(D-md)
   with gradient enclosures from the closed-form partial derivatives evaluated by ball arithmetic.
   A box is accepted iff the lower endpoint of the enclosure is > 0; otherwise it is bisected.
Also rigorously checks the three analytic constants used in the boundary zones B1, B2, B3.
Usage: venv-python arb_stage2_f42.py [c42_override_for_negative_control]
"""
import sys, time
from fractions import Fraction as Fr
from flint import arb, ctx

ctx.prec = 160
c42 = Fr(382885259, 10**9)
if len(sys.argv) > 1:
    c42 = Fr(sys.argv[1])
theta_q = Fr(5302282237, 5 * 10**10)


def A(q):
    q = Fr(q); return arb(q.numerator) / arb(q.denominator)


lam_q = 1 / (2 * (1 - c42))
lam = A(lam_q); omlam = A(1 - lam_q); th = A(theta_q); omth = A(1 - theta_q)
LN2 = arb(2).log()
ONE = arb(1)


def h(p):
    """binary entropy of a pair p=(t, 1-t) -- both complements carried to avoid cancellation near 0 and 1."""
    t, om = p
    return -(t * t.log() + om * om.log()) / LN2


def hp(p):
    t, om = p
    return (om / t).log() / LN2


def pairs(X, Dd):
    """(x, 1-x), (y, 1-y), (s, 1-s), (r, 1-r) for y = x + d, in numerically stable form."""
    u = ONE - X
    y = X + Dd
    v = u - Dd
    if y.mid() > 0.5:
        oms = u * v; ts = ONE - oms
        omr = th * v + omth * oms; tr = ONE - omr
    else:
        ts = X + y - X * y; oms = ONE - ts
        tr = th * y + omth * ts; omr = ONE - tr
    return (X, u), (y, v), (ts, oms), (tr, omr)


def Fval(X, Dd):
    px, py, ps, pr = pairs(X, Dd)
    K2 = h(ps) - py[1] * h(px) - px[1] * h(py)
    return lam * K2 + omlam * h(pr)


def Fgrad(X, Dd):
    px, py, ps, pr = pairs(X, Dd)
    u, v = px[1], py[1]
    hs, hr = hp(ps), hp(pr)
    Fx = lam * (v * (hs - hp(px)) + h(py)) + omlam * hr * omth * v
    Fy = lam * (u * (hs - hp(py)) + h(px)) + omlam * hr * (th + omth * u)
    return Fx, Fy


# ---- analytic constants of B1, B2, B3 ------------------------------------------------------------
def check_boundary_constants():
    l2_1000 = arb(1000).log() / LN2
    B1 = omlam * l2_1000 - 2 * lam
    z = A(Fr(9999, 10**7))
    B2 = omlam * h((z, ONE - z)) - lam * A(Fr(1, 10**4)) * (arb(10**4).log() / LN2)
    B3 = omlam * omth * l2_1000 - lam / LN2
    print("B1 constant  (1-lam)log2(1000)-2lam            lower bound:", B1.lower().str(8), flush=True)
    print("B2 constant  (1-lam)h(9999/1e7)-lam*1e-4*log2(1e4) lower bound:", B2.lower().str(8), flush=True)
    print("B3 constant  (1-lam)(1-th)log2(1000)-lam/ln2   lower bound:", B3.lower().str(8), flush=True)
    return B1.lower() > 0 and B2.lower() > 0 and B3.lower() > 0


# ---- adaptive verification ------------------------------------------------------------------------
a_f = 9.5e-5
b_f = 1 - 9.5e-5
Wd = arb(b_f) - arb(a_f)           # exact dyadic difference
a_ar = arb(a_f)
LIM = arb(1) - arb(1e-6)


def box(L, i, j):
    sc = arb(1) / arb(2 ** L)
    x0 = a_ar + Wd * arb(i) * sc; x1 = a_ar + Wd * arb(i + 1) * sc
    d0 = Wd * arb(j) * sc; d1 = Wd * arb(j + 1) * sc
    return x0, x1, d0, d1


def try_box(L, i, j):
    """returns True iff F>0 is certified on the whole box, False if undecided, None if the box is outside."""
    x0, x1, d0, d1 = box(L, i, j)
    if (x0 + d0).lower() > arb(b_f).upper():
        return None
    if (x1 + d1).upper() > LIM.lower():
        return False
    mx = (x0 + x1) / 2; md = (d0 + d1) / 2
    wx = (x1 - x0) / 2; wd = (d1 - d0) / 2
    X = x0.union(x1); Dd = d0.union(d1)
    try:
        Fm = Fval(mx, md)
        Fx, Fy = Fgrad(X, Dd)
    except Exception:
        return False
    Gx = Fx + Fy; Gd = Fy
    rx = (-wx.upper()).union(wx.upper()); rd = (-wd.upper()).union(wd.upper())
    enc = Fm + Gx * rx + Gd * rd
    return bool(enc.lower() > 0)


def run(maxL=26):
    stack = [(0, 0, 0)]
    n_ok = n_out = 0; deepest = 0; worst = None
    t = time.time()
    while stack:
        L, i, j = stack.pop()
        r = try_box(L, i, j)
        if r is None:
            n_out += 1; continue
        if r:
            n_ok += 1; deepest = max(deepest, L); continue
        if L >= maxL:
            return False, (L, i, j), n_ok, n_out, deepest
        for di in (0, 1):
            for dj in (0, 1):
                stack.append((L + 1, 2 * i + di, 2 * j + dj))
        if (n_ok + n_out) % 20000 == 0 and (n_ok + n_out) > 0:
            print(f"  ... certified {n_ok} boxes, discarded {n_out}, stack {len(stack)}, deepest {deepest} [{time.time()-t:.0f}s]", flush=True)
    return True, None, n_ok, n_out, deepest


if __name__ == "__main__":
    print("c42 used:", float(c42), " lam=", float(lam_q), flush=True)
    okc = check_boundary_constants()
    t0 = time.time()
    ok, bad, n_ok, n_out, deep = run()
    print(f"\ninterior verification: {'PASS' if ok else 'FAIL'}   boxes certified={n_ok}  outside-discarded={n_out}  deepest level={deep}  [{time.time()-t0:.0f}s]")
    if not ok:
        print("undecided box at max depth:", bad)
    print("boundary constants B1,B2,B3 all positive:", okc)
