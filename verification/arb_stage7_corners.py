"""Arb rigorous treatment of the two DIAGONAL corner cell pairs (0,0) and (43,43) for all 8 inequalities.

(0,0):  x<=y<=g1.  With tau_x=sqrt(h(x)/h(g1)) <= tau_y.   Lower-bounding replacements (all valid for x<=y in cell 0):
        h(s), h(r) bounded below via the two-term entropy bound of make_phi (incl. the correction ab/((1-a-b) ln 2)),
        and since w >= 0,  -(p-x)w(y) >= -p w(y).
(43,43): 1-g43 >= u=1-x >= v=1-y.  sigma_x >= sigma_y.  Replacements:
        h(r) = h(kappa v) >= kappa h(v) >= theta h(v)  (concavity, kappa>=theta),  h(s) >= 0 (positive coefficient),
        x,y -> g43 in the (p-x)w terms (w>=0),  x,y -> 1 inside psi (negative coefficient).
After the replacements G >= Phi(a,b), a polynomial (degree <=2 in each of the two tau/sigma variables) whose coefficients are
extracted rigorously; the order-0/1 parts come from forward-mode AD (they must be exact zeros or nonnegative and are then dropped),
and the remaining part is  s^2 * psi(t,s)  with t in [0,1], s in [0,1].  We verify psi > 0 on [0,1]^2 by interval recursion.
"""
import sys, os, importlib.util
from fractions import Fraction
from flint import arb, ctx

_spec = importlib.util.spec_from_file_location("s5", os.path.join(os.path.dirname(os.path.abspath(__file__)), "arb_stage5_pointwise.py"))
S = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(S)
ctx.prec = 160
ONE = S.ONE


def make_phi(pair, name, which):
    """Lower-bounding replacements (every one is a rigorous inequality, see the module docstring):
       (0,0):  exact identity (nats, eta = binary entropy, z = a+b):
                   eta(a+b) = eta(a) + eta(b) - z eta(a/z) - [u(a)+u(b)-u(a+b)],   u(t) = (1-t) ln(1/(1-t)).
               u is CONCAVE (u'' = -1/(1-t) < 0), so the bracket is >= 0 (NOT <= 0); it equals
               int_0^a int_0^b ds dt/(1-s-t) <= ab/(1-a-b).  Hence (bits)
                   h(a+b) >= h(a) + h(b) - z h(a/z) - ab/((1-a-b) ln 2).
               [An earlier version dropped the last term, claiming u convex; that bound is false by ~ab/ln 2.]
               Used with a = y, b = kappa x (kappa_r=(1-theta)(1-g1), kappa_s=1-g1; r >= y+kappa_r x, s >= y+kappa_s x,
               h increasing below 1/2), h(kappa x) >= kappa h(x) (concavity), and z <= h(z)/L1 for z <= g1, L1 = log2(1/g1):
                   z h(y/z) = y phi(q) <= (h(y)/L1) phi(t^2),        q = x/y <= h(x)/h(y) = t^2,
                   ab/((1-a-b) ln 2) <= kappa h(g1)^2 t^2 s^4 / (L1^2 (1-2 g1) ln 2)   (x,y <= h(.)/L1, a+b <= 2 g1).
               Both losses are subtracted in certify_psi (they are not polynomial in tau).
       (43,43): u=1-x <= h(u)/L0, v=1-y <= h(v)/L0 (L0=log2(1000)); (p-x)w terms keep u,v this way;
               h(r) >= theta h(v); h(s) >= 0; psi uses x<=1."""
    g1 = S.G_ARB[1]
    L1 = (ONE / g1).log() / S.LN2
    L0 = arb(1000).log() / S.LN2
    if pair == "00":
        # h(z) >= h(y) + h(kappa x) - z h(y/z) - ab/((1-z) ln 2),  z=y+kappa x = y(1+kappa q), q=x/y<=t^2 (t=tau_x/tau_y);
        # both losses  y*phi(q) <= (h(y)/L1)*phi(t_hi^2)  and  E t^2 s^4  are subtracted in certify_psi.
        kr = S.omth * (1 - g1); ks = 1 - g1
        def f(a, b):
            hx = S.HG[1] * a * a; hy = S.HG[1] * b * b
            return S.G_value(name, which, arb(0), 0, arb(0), 0, False, sx_tau=a, sy_tau=b,
                             ov={"h0": hy + ks * hx, "hr": hy + kr * hx, "xw": arb(0), "yw": arb(0)})
    else:
        def f(a, b):
            hu = S.HG[43] * a * a; hv = S.HG[43] * b * b
            xw = 1 - hu / L0                      # x = 1-u >= 1 - h(u)/L0
            yw = 1 - hv / L0
            hr = S.th * hv
            return S.G_value(name, which, ONE, 43, ONE, 43, False, sx_tau=a, sy_tau=b,
                             ov={"h0": arb(0) * (a * b), "hr": hr, "xw": xw, "yw": yw, "xpsi": ONE, "ypsi": ONE})
    return f


def coefficients(pair, name, which):
    f = make_phi(pair, name, which)
    zero = arb(0)
    # order 0 and 1 : exact via AD
    # (sx_tau, sy_tau are the two variables; G_value forwards them to cell-0/43 mode)
    F0 = f(S.D(zero, ONE, zero), S.D(zero, zero, ONE))
    c00, c10, c01 = F0.v, F0.a, F0.b
    # full bi-quadratic coefficients from the 3x3 grid {0,1,-1}^2
    pts = (0, 1, -1)
    vals = {(a, b): f(arb(a), arb(b)) for a in pts for b in pts}
    W = {0: (1, 0, 0), 1: (0, arb(1) / 2, -arb(1) / 2), 2: (-1, arb(1) / 2, arb(1) / 2)}
    C = {}
    for j in range(3):
        for k in range(3):
            s = arb(0)
            for ia, a in enumerate(pts):
                for ib, b in enumerate(pts):
                    w = W[j][ia] * W[k][ib]
                    if not (isinstance(w, int) and w == 0):
                        s += w * vals[(a, b)]
            C[(j, k)] = s
    return (c00, c10, c01), C


def psi_terms(pair, C):
    """psi(t,s) = sum_{j+k>=2} c_jk t^e s^(j+k-2),  e = j (pair 00: tau_x = t s) or k (pair 43: sigma_y = t s)."""
    T = []
    for (j, k), c in C.items():
        if j + k >= 2:
            T.append((c, (j if pair == "00" else k), j + k - 2))
    return T


def psi_eval(T, t, s):
    tot = arb(0)
    for c, e, m in T:
        tot += c * (t ** e) * (s ** m)
    return tot


def loss_fn(kappa):
    """phi(q) = (1+kappa q) h(1/(1+kappa q)),  increasing in q on [0,1]."""
    def phi(q):
        z = 1 + kappa * q
        return z * S.h_exact_pt(1 / z)
    return phi


def certify_psi(pair, T, low, loss=None, maxdepth=22, s0=Fraction(1, 2)):
    """Certify  Phi >= 0  on the whole cone.  Two regions in (t,s):
         s in [0,s0] : psi(t,s) = Phi_main/s^2 with the nonnegative order-0/1 terms dropped,
         s in [s0,1] : the full Phi = c00 + c10 (..) + c01 (..) + s^2 psi.
       loss = (coef, phi, L1, E): subtract  coef * h(g1)/L1 * phi(t_hi^2) + E t^2 s^2  (times s^2 in the full region)
       [pair 00 only; E = coef kappa h(g1)^2/(L1^2 (1-2 g1) ln 2) is the correction term of the two-term entropy bound]."""
    c00, c10, c01 = low
    n = 0
    stack = [((Fraction(0), Fraction(1)), (Fraction(0), Fraction(1)), 0)]
    while stack:
        (t0, t1), (sa, sb_), d = stack.pop()
        n += 1
        tb = arb(t0.numerator) / arb(t0.denominator); tb = tb.union(arb(t1.numerator) / arb(t1.denominator))
        sb = arb(sa.numerator) / arb(sa.denominator); sb = sb.union(arb(sb_.numerator) / arb(sb_.denominator))
        val = psi_eval(T, tb, sb)
        if loss is not None:
            coef, phi, L1, E = loss
            t1a = arb(t1.numerator) / arb(t1.denominator)
            val = val - coef * S.HG[1] * phi(t1a * t1a) / L1 - E * tb * tb * sb * sb
        # two independent sufficient conditions on the box (both rigorous):
        #   (i)  psi - loss > 0   (low-order parts are >= 0 and may be dropped:  Phi >= s^2 (psi - loss))
        #   (ii) full  Phi = low-order + s^2 (psi - loss) > 0
        if pair == "00":
            low_val = c00 + c10 * tb * sb + c01 * sb
        else:
            low_val = c00 + c10 * sb + c01 * tb * sb
        full = low_val + sb * sb * val
        if val.lower() > 0 or full.lower() > 0:
            continue
        if d >= maxdepth:
            return False, (float(t0), float(t1), float(sa), float(sb_), float(val.lower().mid())), n
        if (t1 - t0) >= (sb_ - sa):
            m = (t0 + t1) / 2
            stack += [((t0, m), (sa, sb_), d + 1), ((m, t1), (sa, sb_), d + 1)]
        else:
            m = (sa + sb_) / 2
            stack += [((t0, t1), (sa, m), d + 1), ((t0, t1), (m, sb_), d + 1)]
    return True, None, n


if __name__ == "__main__":
    allok = True
    for pair in ("00", "43"):
        for name in ("Lfl", "cs", "gt", "chi"):
            for which in (1, 2):
                try:
                    (c00, c10, c01), C = coefficients(pair, name, which)
                    low_ok = bool(c00.lower() >= 0) and bool(c10.lower() >= 0) and bool(c01.lower() >= 0)
                    T = psi_terms(pair, C)
                    loss = None
                    if pair == "00":
                        g1 = S.G_ARB[1]
                        L1 = (ONE / g1).log() / S.LN2
                        kap = (S.omth * (1 - g1)) if which == 1 else (1 - g1)
                        coef = ONE if which == 1 else S.lam
                        E = coef * kap * S.HG[1] ** 2 / (L1 ** 2 * (1 - 2 * g1) * S.LN2)
                        loss = (coef, loss_fn(kap), L1, E)
                    ok, bad, n = certify_psi(pair, T, (c00, c10, c01), loss) if low_ok else (False, None, 0)
                    allok &= ok and low_ok
                    print(f"pair ({pair[0]}{pair[1]}) {name:>3} G{which}: low-order parts >=0: {low_ok}  "
                          f"[c00={float(c00.mid()):+.2e} rad{float(c00.rad()):.0e}, c10={float(c10.mid()):+.2e}, c01={float(c01.mid()):+.2e}]  "
                          f"psi>0 on [0,1]^2: {ok}  ({n} boxes)" + ("" if ok else f"  FAIL at {bad}"), flush=True)
                except Exception as e:
                    allok = False
                    print(f"pair {pair} {name} G{which}: ERROR {type(e).__name__}: {e}", flush=True)
    print("\nALL DIAGONAL CORNER CHECKS CERTIFIED:", allok)
