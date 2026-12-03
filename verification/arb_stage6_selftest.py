"""Unit tests for the strip machinery: (1) tau-mode == original at x in cell 0;  (2) Ly linear form == original near y=1."""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
CERTS = _os.path.join(_os.path.dirname(_HERE), "certificates", "cp19_clean_certs_0383180.npz")
import importlib.util, sys, random
from fractions import Fraction as Fr
from flint import arb

sys.argv = ["x"]
spec = importlib.util.spec_from_file_location("s5", _os.path.join(_HERE, "arb_stage5_pointwise.py"))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
ONE = m.ONE
rng = random.Random(11)
worst_tau = arb(0); worst_ly = arb(0); n1 = n2 = 0

for name in ("Lfl", "cs", "gt", "chi"):
    for which in (1, 2):
        # (1) tau mode
        for _ in range(25):
            x = arb(10 ** rng.uniform(-14, -2.7))
            j = rng.randint(1, 42)
            y = arb(m.G_ARB[j].mid() + (m.G_ARB[j + 1].mid() - m.G_ARB[j].mid()) * arb(rng.random() * 0.98 + 0.01))
            tau = (m.h_exact_pt(x) / m.HG[1]).sqrt()
            a = m.G_value(name, which, x, 0, y, j, False)
            b = m.G_value(name, which, x, 0, y, j, False, sx_tau=tau)
            diff = abs(float((a - b).mid())) if True else 0
            worst_tau = max(worst_tau, arb(diff)); n1 += 1
        # (2) Ly mode:  x in cell i (0..42), v tiny
        for _ in range(25):
            i = rng.randint(0, 42)
            gi, gi1 = m.G_ARB[i], m.G_ARB[i + 1]
            x = gi + (gi1 - gi) * arb(rng.random() * 0.98 + 0.01)
            v = arb(10 ** rng.uniform(-14, -3))
            y = ONE - v
            ref = m.G_value(name, which, x, i, y, 43, False)
            L = m.G_value(name, which, x, i, None, 43, False, ly=True)
            u = ONE - x; kap = m.th + m.omth * u
            f = {"c": ONE, "H": m.h_exact_pt(v), "v": v, "vH": v * m.h_exact_pt(v),
                 "K": m.h_exact_pt(kap * v), "U": m.h_exact_pt(u * v)}
            val = sum((L.c[k] * f[k] for k in L.c), arb(0))
            diff = abs(float((ref - val).mid())); worst_ly = max(worst_ly, arb(diff)); n2 += 1
            if diff > 1e-20:
                print("MISMATCH", name, which, i, float(v.mid()), diff, sorted(L.c.keys()))
print(f"tau-mode vs original: {n1} points, max |diff| = {worst_tau.str(3)}")
print(f"Ly-mode  vs original: {n2} points, max |diff| = {worst_ly.str(3)}")
