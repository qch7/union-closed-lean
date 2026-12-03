"""Arb re-verification of the finite-point inequalities of Blueprint 4.3 (all N >= 1300), steps 4-5.

 * C_B,cont > 0, end-point checks of u_B, Const_cont,
 * min_{t in [0,1]} P_cont(t)  as a RIGOROUS lower bound: P_cont is piecewise C^2 and convex on each piece, so for any
   s in a piece [a,b] the tangent inequality  P(t) >= P(s) + P'(s)(t-s)  gives  P >= P(s)+min(P'(s)(a-s), P'(s)(b-s)).
   s is located by float bisection (not trusted); all P, P' values are arb balls.
 * final margin with E_A = 0 (exact Fubini simplification) and also with the code's conservative E_A.
"""
from fractions import Fraction as Fr
from flint import arb, ctx
import mpmath as mp

ctx.prec = 300


def A(q):
    q = Fr(q); return arb(q.numerator) / arb(q.denominator)


c42 = Fr(382885259, 10**9); t0 = Fr(83, 250); delta = Fr(3, 10); Hc = Fr(21, 25)
L = Fr(33083, 50_000_000); cs = Fr(94691, 2_000_000); gt = Fr(152303, 10_000_000); chi = Fr(36061, 2_000_000)
Hmax = Fr(480129, 500000); N0 = 1300
aA = Fr(964636, 10**6); aB = Fr(35364, 10**6)
tA = Fr(4174739, 10**7); tB1 = Fr(666112, 10**7); tB2 = Fr(2905759, 10**7); Cbase = Fr(-797830, 10**9)
kA = (c42 - t0) * aA * cs
NWF = [(Fr(138322, 10**9), Fr(221, 600), Fr(184, 600)), (Fr(53195, 10**9), Fr(233, 600), Fr(196, 600)),
       (Fr(114711, 10**9), Fr(245, 600), Fr(208, 600)), (Fr(87027, 10**9), Fr(245, 600), Fr(221, 600)),
       (Fr(111819, 10**9), Fr(257, 600), Fr(233, 600)), (Fr(89106, 10**9), Fr(269, 600), Fr(245, 600))]
capB = aB * chi

ell = lambda t: -(arb(1) - t).log()                       # -ln(1-t)
Lam = lambda t: t + (arb(1) - t) * (arb(1) - t).log()    # int_0^t -ln(1-u) du

cr = [1 - (1 - A(x)) ** (arb(1) / A(y)) if False else 1 - ((1 - A(x)).log() / A(y)).exp() for (_, x, y) in NWF]
# -- scalar facts --------------------------------------------------------------------------------------
CB_cont = A(aA + aB) * A(gt) - A(1 - c42) * A(aA * cs) * ell(A(tA))
uB_at = lambda t: -A(Cbase) - A(kA) * ell(A(t))
print("C_B,cont lower bound                       :", CB_cont.lower().str(6), " (>0 required)")
print("u_B(tB1) - alphaB*chi  upper bound          :", (uB_at(tB1) - A(capB)).upper().str(6), " (<=0 required)")
print("u_B(tB2) lower bound                       :", uB_at(tB2).lower().str(6), " (>=0 required)")
ok_scalar = CB_cont.lower() > 0 and (uB_at(tB1) - A(capB)).upper() <= 0 and uB_at(tB2).lower() >= 0


# -- P_cont and its derivative ---------------------------------------------------------------------------
def Acont(t):
    if t <= A(tA).lower():
        return A(kA) * Lam(t)
    return A(kA) * (Lam(A(tA)) + (t - A(tA)) * ell(A(tA)))


def Bcont(t, piece):
    if piece == "B1":
        return A(capB) * t
    mid_part = lambda tt: A(capB) * A(tB1) - A(Cbase) * (tt - A(tB1)) - A(kA) * (Lam(tt) - Lam(A(tB1)))
    if piece == "mid":
        return mid_part(t)
    return mid_part(A(tB2))


def pieces():
    pts = sorted(set([Fr(0), tB1, tB2, tA, Fr(1)] + [y for (_, _, y) in NWF]))
    return list(zip(pts[:-1], pts[1:]))


def pieceB(a, b):
    m = (a + b) / 2
    return "B1" if m < tB1 else ("mid" if m < tB2 else "post")


def P(t, a, b):
    pb = pieceB(a, b)
    val = -(A(aA + aB) * A(L) + sum((A(nu) for nu, _, _ in NWF), arb(0))) * t
    for (nu, x, y), c in zip(NWF, cr):
        val += A(nu) * c * (t if (a + b) / 2 < y else A(y))
    return val + Acont(t) + Bcont(t, pb)


def dP(t, a, b):
    pb = pieceB(a, b); m = (a + b) / 2
    val = -(A(aA + aB) * A(L) + sum((A(nu) for nu, _, _ in NWF), arb(0)))
    for (nu, x, y), c in zip(NWF, cr):
        if m < y:
            val += A(nu) * c
    val += A(kA) * ell(t if m < tA else A(tA))
    if pb == "B1":
        val += A(capB)
    elif pb == "mid":
        val += -A(Cbase) - A(kA) * ell(t)
    return val


def find_s(a, b):
    f = lambda tt: float(dP(arb(float(tt)), a, b).mid())
    lo, hi = float(a), float(b)
    if f(lo) >= 0: return arb(a.numerator) / a.denominator if isinstance(a, Fr) and False else A(a)
    if f(hi) <= 0: return A(b)
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(mid) < 0: lo = mid
        else: hi = mid
    return arb(lo)


Mcont = None
print("\npiece [a,b]           s            lower bound of P on piece")
for (a, b) in pieces():
    s = find_s(a, b)
    Ps = P(s, a, b); dPs = dP(s, a, b)
    lb = Ps + (dPs * (A(a) - s)).min(dPs * (A(b) - s)) if hasattr(arb, "min") else None
    if lb is None:
        t1, t2 = dPs * (A(a) - s), dPs * (A(b) - s)
        lb = Ps + (t1 if t1.upper() < t2.lower() else (t2 if t2.upper() < t1.lower() else arb(min(float(t1.lower()), float(t2.lower())))))
    lbv = lb.lower()
    print(f"[{float(a):.6f},{float(b):.6f}]  s={float(s.mid()):.6f}  P>= {lbv.str(8)}")
    Mcont = lbv if Mcont is None or lbv < Mcont else Mcont
Mcont = Mcont.min(arb(0)) if hasattr(Mcont, "min") else (Mcont if Mcont < 0 else arb(0))
print("\nM_cont = min_t P_cont(t)  rigorous lower bound:", Mcont.str(10), "   (blueprint: -5.642602e-06)")

# -- Const_cont, errors, final margins -------------------------------------------------------------------
int_uB = Bcont(arb(1), "post")
Const_cont = sum((A(nu) * (1 - A(x)) * A(delta) for nu, x, y in NWF), arb(0)) - A(Hc) * int_uB
print("Const_cont lower bound                     :", Const_cont.lower().str(8), "   (blueprint: +7.310170e-06)")
EB = A(capB)
Enwf = sum((A(nu) * (cr_i + (arb(1).min(1 - A(x) + arb(1) / N0)) ** (arb(1) / A(y) - 1)) for (nu, x, y), cr_i in zip(NWF, cr)), arb(0)) \
    if hasattr(arb, "min") else None
if Enwf is None:
    terms = []
    for (nu, x, y), cr_i in zip(NWF, cr):
        base = min(Fr(1), 1 - x + Fr(1, N0))
        terms.append(A(nu) * (cr_i + A(base) ** (arb(1) / A(y) - 1)))
    Enwf = sum(terms, arb(0))
print("E_nwf upper bound                          :", Enwf.upper().str(8), "   (blueprint: 6.888476e-04)")
margin0 = Const_cont + A(Hmax) * (Mcont - (EB + Enwf) / N0)
print("FINAL margin  (E_A = 0 exact Fubini)        :", margin0.lower().str(8), "   (blueprint: +9.1200e-07)")
EA_code = A(kA) * A(tA) * (1 + 1 / ((1 - A(tA)) * N0))
margin1 = Const_cont + A(Hmax) * (Mcont - (EA_code + EB + Enwf) / N0)
print("FINAL margin  (code's conservative E_A)     :", margin1.lower().str(8), "   (blueprint: +1.9440e-07)")
print("\nALL SCALAR CHECKS OK:", bool(ok_scalar and margin0.lower() > 0 and margin1.lower() > 0))
