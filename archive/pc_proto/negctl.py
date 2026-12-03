"""negative control for int2_proto: shift G by its sampled minimum +- delta"""
import sys, int2_proto as I
from fractions import Fraction as Fr
nm, w, i, j = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
F = I.coeffs(nm, w, i, j); M = I.full_q(F)
gi, gi1, gj, gj1 = I.gq[i], I.gq[i + 1], I.gq[j], I.gq[j + 1]
N = 120; best = None
for a in range(N + 1):
    for b in range(N + 1):
        x = gi + (gi1 - gi) * Fr(a, N); y = gj + (gj1 - gj) * Fr(b, N)
        if y < x or x <= 0: continue
        z, *_ = I.zjet(I.qI(x), I.qI(y), (1, 0), (0, 1), i, j)
        g = I.Fval(F, z)[0] / I.ONE
        if best is None or g < best[0]: best = (g, float(x), float(y))
print("sampled min", best)
for sgn in (-1, +1):
    d = best[0] + sgn * 1e-7
    F2 = I.Quad(I.sub(F.c, I.qI(Fr(d))), F.a, F.q)
    orig = I.coeffs
    I.coeffs = lambda *a, F2=F2: F2
    r = I.run((nm, w, i, j), budget=200_000, maxL=30)
    I.coeffs = orig
    print("shift min", "-1e-7" if sgn < 0 else "+1e-7", "->", r)
