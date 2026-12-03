"""Review: re-run the (0,0) diagonal-corner check of arb_stage7_corners.py with the CORRECTED lemma.

arb_stage7 uses  h(a+b) >= h(a) + h(b) - (a+b) h(a/(a+b))   (a = y, b = kappa x),
justified by "u(z) = (1-z) ln(1/(1-z)) is convex".  But u'' = -1/(1-z) < 0, u is concave, and the inequality is
FALSE by about ab/ln2.  Exact identity (nats):  eta(a+b) = eta(a) + eta(b) - z eta(a/z) - [u(a)+u(b)-u(a+b)],
with  0 <= u(a)+u(b)-u(a+b) = int_0^a int_0^b ds dt/(1-s-t) <= ab/(1-a-b).
Correct bound (bits):  h(a+b) >= h(a) + h(b) - z h(a/z) - ab/((1-a-b) ln 2).
Here ab = kappa x y <= kappa (h(g1)/L1)^2 tau_x^2 tau_y^2 = kappa (h(g1)/L1)^2 t^2 s^4,  1-a-b >= 1-2 g1.
So Phi >= s^2 (psi - loss - E t^2 s^2) with E = coef kappa h(g1)^2 / (L1^2 (1-2 g1) ln 2).
"""
import os, importlib.util
from fractions import Fraction
from flint import arb

_spec = importlib.util.spec_from_file_location("s7", os.path.join(os.path.dirname(os.path.abspath(__file__)), "arb_stage7_corners.py"))
S7 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(S7)
S = S7.S; ONE = S7.ONE


def certify(T, low, loss, E, maxdepth=26):
    c00, c10, c01 = low
    stack = [((Fraction(0), Fraction(1)), (Fraction(0), Fraction(1)), 0)]; n = 0
    A = lambda q: arb(q.numerator) / arb(q.denominator)
    while stack:
        (t0, t1), (sa, sb_), d = stack.pop(); n += 1
        tb = A(t0).union(A(t1)); sb = A(sa).union(A(sb_))
        coef, phi, L1 = loss
        val = S7.psi_eval(T, tb, sb) - coef * S.HG[1] * phi(A(t1) * A(t1)) / L1 - E * tb * tb * sb * sb
        full = c00 + c10 * tb * sb + c01 * sb + sb * sb * val
        if val.lower() > 0 or full.lower() > 0:
            continue
        if d >= maxdepth:
            return False, (float(t0), float(t1), float(sa), float(sb_)), n
        if (t1 - t0) >= (sb_ - sa):
            m = (t0 + t1) / 2; stack += [((t0, m), (sa, sb_), d + 1), ((m, t1), (sa, sb_), d + 1)]
        else:
            m = (sa + sb_) / 2; stack += [((t0, t1), (sa, m), d + 1), ((t0, t1), (m, sb_), d + 1)]
    return True, None, n


if __name__ == "__main__":
    allok = True
    g1 = S.G_ARB[1]; L1 = (ONE / g1).log() / S.LN2
    for name in ("Lfl", "cs", "gt", "chi"):
        for which in (1, 2):
            (c00, c10, c01), C = S7.coefficients("00", name, which)
            low_ok = bool(c00.lower() >= 0) and bool(c10.lower() >= 0) and bool(c01.lower() >= 0)
            T = S7.psi_terms("00", C)
            kap = (S.omth * (1 - g1)) if which == 1 else (1 - g1)
            coef = ONE if which == 1 else S.lam
            E = coef * kap * S.HG[1] ** 2 / (L1 ** 2 * (1 - 2 * g1) * S.LN2)
            ok0, _, n0 = certify(T, (c00, c10, c01), (coef, S7.loss_fn(kap), L1), arb(0))
            ok, bad, n = certify(T, (c00, c10, c01), (coef, S7.loss_fn(kap), L1), E)
            allok &= ok and low_ok
            print(f"(0,0) {name:>3} G{which}: low>=0 {low_ok} | original lemma: {ok0} ({n0} boxes) | "
                  f"corrected (E={float(E.mid()):.2e}): {ok} ({n} boxes)" + ("" if ok else f" FAIL {bad}"), flush=True)
    print("\nCORRECTED (0,0) CORNER CERTIFIED:", allok)
