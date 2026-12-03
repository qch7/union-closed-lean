"""Structural-identity audit for stage 6: (a) y-edge formal-linear-form representation
   G(x,1-v) = c(x) + a_H h(v) + a_v v + a_vH v h(v) + a_K h(kappa(x) v) + a_U h((1-x) v)   (Ly from arb_stage5/6)
(b) corner polynomial  G(x,1) = A + B tau + C tau^2 + [G2: x*w44]   with tau = sqrt(h(x)/h(g1))
against the independent Lean-text evaluator in crosscheck_lean_defs.py."""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
CERTS = _os.path.join(_os.path.dirname(_HERE), "certificates", "cp19_clean_certs_0383180.npz")
import random, importlib.util, sys
from fractions import Fraction as Fr
from mpmath import mp, mpf, sqrt
_sp = importlib.util.spec_from_file_location("X", _os.path.join(_HERE, "crosscheck_lean_defs.py")); X = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(X)
s5 = X.s5
spec = importlib.util.spec_from_file_location("s6", _os.path.join(_HERE, "arb_stage6_strips.py")); s6 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s6)
mp.dps = 40; random.seed(11)
th, omth = mpf(4) / 25, 1 - mpf(4) / 25
def val_ly(L, xq, v):
    kappa = th + omth * (1 - xq)
    f = {"c": mpf(1), "H": X.hb(v), "v": v, "vH": v * X.hb(v), "K": X.hb(kappa * v), "U": X.hb((1 - xq) * v)}
    tot = mpf(0)
    for k, cf in L.c.items():
        c = cf if not hasattr(cf, "mid") else mpf(cf.mid().str(40, radius=False))
        tot += c * f[k]
    return tot
worst_a = mpf(0); na = 0
for _ in range(200):
    x = Fr(random.uniform(0.0021, 0.97)).limit_denominator(10**9); xq = mpf(x.numerator) / x.denominator
    i = X.cell(xq)
    v = Fr(10) ** (-random.uniform(3.0, 9.0)); v = v.limit_denominator(10**13) if hasattr(v, "limit_denominator") else v
    v = Fr(random.choice([1e-3, 1e-4, 1e-5, 1e-6, 1e-8]) * random.uniform(0.2, 1.0)).limit_denominator(10**15)
    vq = mpf(v.numerator) / v.denominator
    for n, c in X.CERTS.items():
        for which in (1, 2):
            L = s5.G_value(n, which, s5.Q(x), i, None, 43, False, ly=True)
            rep = val_ly(L, xq, vq)
            y = 1 - vq
            ind = X.G1fun(c, xq, y) if which == 1 else X.G2_lean(c, xq, y)
            d = abs(rep - ind); worst_a = max(worst_a, d); na += 1
print(f"(a) y-edge representation: {na} comparisons, max |rep - independent G| = {float(worst_a):.3e}")
worst_b = mpf(0); nb = 0
for _ in range(100):
    xs = Fr(random.choice([1e-9, 1e-6, 1e-4, 1e-3, 2e-3]) * random.uniform(0.01, 1.0)).limit_denominator(10**15)
    xq = mpf(xs.numerator) / xs.denominator
    tau = sqrt(X.hb(xq) / X.H[1])
    for n, c in X.CERTS.items():
        for which in (1, 2):
            A, B, C = s6.c_quadratic(n, which)
            f = lambda a: mpf(a.mid().str(40, radius=False))
            poly = f(A) + f(B) * tau + f(C) * tau ** 2
            ind = X.G1fun(c, xq, mpf(1)) if which == 1 else X.G2_lean(c, xq, mpf(1))
            extra = xq * c.w[44] if which == 2 else mpf(0)
            d = abs(ind - poly - extra); worst_b = max(worst_b, d); nb += 1
print(f"(b) corner polynomial: {nb} comparisons, max |G(x,1) - (A+B tau+C tau^2 [+x w44])| = {float(worst_b):.3e}")
